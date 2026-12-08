#!/usr/bin/env python3
"""
kl_eval.py - Exact & Top-K Teacher-Forcing KL Divergence Evaluator vs BF16 Reference.

Evaluates quantization loss across vLLM (BF16/FP8/NVFP4), SGLang, llama.cpp (GGUF),
Basalt (FP4 packs), and Hyperflare on pre-tokenized Chinese + English SFT datasets
(e.g. UltraData-SFT-2605 ZH+EN), ensuring every engine scores the EXACT SAME token IDs.

Subcommands:
  extract-ref  Build reusable BF16 reference (.safetensors, basalt-quality-v2 compatible)
               via OpenAI /v1/completions prompt_logprobs, vLLM offline LLM, or SGLang /generate.
  eval-openai  Evaluate an OpenAI-compatible (/v1/completions prompt_logprobs or echo+logprobs)
               or SGLang native (/generate) server against a saved BF16 reference.
  eval-basalt  Evaluate a Basalt .basalt pack via `basalt --serve --ppl-out` (top-K or full-vocab).
  eval-llama   Evaluate a llama.cpp GGUF with exact full-vocab FP32/FP64 log-softmax via
               `llama_kl_project.cpp` linked against an existing llama.cpp build.
  compare      Render a side-by-side Markdown comparison table across saved JSON reports.
  self-test    Run built-in math & end-to-end verification (0.0000 identical KL + analytic KL match).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import http.client
import json
import math
import os
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from safetensors import safe_open
    from safetensors.numpy import load_file as st_load_file
    from safetensors.numpy import save_file as st_save_file

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


KL_EVAL_VERSION = "1.0.0"
EPS_TAIL = 1e-30
EPS_P = 1e-12


# ---------------------------------------------------------------------------
# HTTP Client (Stdlib Only, Thread-Safe)
# ---------------------------------------------------------------------------


class SimpleHTTPClient:
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: float = 300.0,
        insecure: bool = False,
    ) -> None:
        self.raw_base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.raw_base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid --base-url: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        if base_path.endswith("/v1"):
            self.api_prefix = base_path
            self.root_prefix = base_path[:-3]
        else:
            self.api_prefix = f"{base_path}/v1"
            self.root_prefix = base_path
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.extra_headers = dict(extra_headers or {})
        self.timeout = float(timeout)
        self.ssl_ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()

    def _conn(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        to = self.timeout if timeout is None else timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=to, context=self.ssl_ctx)
        return http.client.HTTPConnection(self.host, self.port, timeout=to)

    def _headers(self, content_type: Optional[str] = None) -> Dict[str, str]:
        h = {"Accept": "application/json", "User-Agent": f"kl-eval/{KL_EVAL_VERSION}", "Connection": "close"}
        if content_type:
            h["Content-Type"] = content_type
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(self.extra_headers)
        return h

    def request_json(
        self, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Tuple[int, Any]:
        conn = self._conn(timeout=timeout)
        try:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            conn.request(method, path, body=raw, headers=self._headers("application/json" if raw else None))
            resp = conn.getresponse()
            txt = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return resp.status, txt[:1000]
            return resp.status, json.loads(txt)
        finally:
            conn.close()

    def detect_model(self) -> Optional[str]:
        st, data = self.request_json("GET", f"{self.api_prefix}/models", timeout=15.0)
        if st == 200 and isinstance(data, dict):
            models = data.get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
        return None


# ---------------------------------------------------------------------------
# Reference Safetensors / NPZ I/O (basalt-quality-v2 compatible)
# ---------------------------------------------------------------------------


def load_dataset_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "token_ids" not in rec or "roles" not in rec:
                raise ValueError(f"Record {rec.get('id')} missing pre-tokenized 'token_ids' or 'roles'")
            records.append(rec)
    return records


def save_reference(
    out_path: str,
    tensors: Dict[str, np.ndarray],
    metadata: Dict[str, str],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if out_path.endswith(".npz"):
        np.savez_compressed(
            out_path,
            **tensors,
            __metadata_json__=np.array(json.dumps(metadata, ensure_ascii=False)),
        )
        return
    if not HAS_SAFETENSORS:
        raise RuntimeError("safetensors is not installed; install safetensors or use a .npz output path.")
    st_save_file(tensors, out_path, metadata=metadata)


def load_reference(ref_path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if ref_path.endswith(".npz"):
        z = np.load(ref_path, allow_pickle=False)
        tensors = {k: z[k] for k in z.files if k != "__metadata_json__"}
        meta_raw = json.loads(str(z["__metadata_json__"])) if "__metadata_json__" in z.files else {}
    else:
        if not HAS_SAFETENSORS:
            raise RuntimeError("safetensors is not installed; cannot read .safetensors reference.")
        tensors = st_load_file(ref_path)
        with safe_open(ref_path, framework="numpy") as f:
            meta_raw = dict(f.metadata() or {})

    meta: Dict[str, Any] = dict(meta_raw)
    for k in ("ids", "langs", "source_configs", "source_splits", "settings"):
        if k in meta and isinstance(meta[k], str):
            try:
                meta[k] = json.loads(meta[k])
            except json.JSONDecodeError:
                pass
    return tensors, meta


# ---------------------------------------------------------------------------
# Prompt Logprobs Fetchers (OpenAI /v1/completions & SGLang /generate)
# ---------------------------------------------------------------------------


def _parse_prompt_logprobs_vllm(
    plp: List[Any],
    token_ids: Sequence[int],
) -> List[Optional[Tuple[Dict[int, float], Optional[float]]]]:
    """
    Parse vLLM/Hyperflare prompt_logprobs list aligned with token_ids.
    Element `i+1` (predicting token_ids[i+1] given 0..i) is returned at index `i`.
    Returns list of length len(token_ids): pos `i` -> (id_to_lp, target_lp) or None.
    """
    n = len(token_ids)
    out: List[Optional[Tuple[Dict[int, float], Optional[float]]]] = [None] * n
    if not plp or len(plp) < 2:
        return out
    limit = min(len(plp), n)
    for j in range(1, limit):
        entry = plp[j]
        if not isinstance(entry, dict) or not entry:
            continue
        id_map: Dict[int, float] = {}
        for k_str, v in entry.items():
            try:
                tid = int(k_str)
            except (ValueError, TypeError):
                continue
            if isinstance(v, dict):
                lp = v.get("logprob")
            else:
                lp = v
            if lp is None:
                continue
            lpf = float(lp)
            if math.isfinite(lpf):
                id_map[tid] = lpf
        if not id_map:
            continue
        target_id = int(token_ids[j])
        target_lp = id_map.get(target_id)
        out[j - 1] = (id_map, target_lp)
    return out


def _parse_echo_logprobs_openai(
    lp_obj: Dict[str, Any],
    token_ids: Sequence[int],
) -> List[Optional[Tuple[Dict[int, float], Optional[float]]]]:
    """Parse OpenAI legacy `echo=True, logprobs=K, return_tokens_as_token_ids=True` response."""
    n = len(token_ids)
    out: List[Optional[Tuple[Dict[int, float], Optional[float]]]] = [None] * n
    tok_lps = lp_obj.get("token_logprobs") or []
    top_lps = lp_obj.get("top_logprobs") or []
    limit = min(len(tok_lps), len(top_lps), n)
    for j in range(1, limit):
        top_d = top_lps[j]
        if not isinstance(top_d, dict) or not top_d:
            continue
        id_map: Dict[int, float] = {}
        for k_str, val in top_d.items():
            tid: Optional[int] = None
            if isinstance(k_str, str) and k_str.startswith("token_id:"):
                try:
                    tid = int(k_str.split(":", 1)[1])
                except ValueError:
                    tid = None
            else:
                try:
                    tid = int(k_str)
                except (ValueError, TypeError):
                    tid = None
            if tid is not None and val is not None and math.isfinite(float(val)):
                id_map[tid] = float(val)
        tlp = tok_lps[j]
        target_lp = float(tlp) if (tlp is not None and math.isfinite(float(tlp))) else None
        if target_lp is not None:
            id_map.setdefault(int(token_ids[j]), target_lp)
        if id_map:
            out[j - 1] = (id_map, target_lp)
    return out


def fetch_prompt_logprobs_openai(
    client: SimpleHTTPClient,
    model: str,
    token_ids: List[int],
    k_logprobs: int,
    backend: str = "openai",
) -> List[Optional[Tuple[Dict[int, float], Optional[float]]]]:
    """Fetch per-position prompt logprobs from vLLM/SGLang/Hyperflare over HTTP."""
    if backend == "sglang-native":
        body = {
            "input_ids": token_ids,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True,
            "top_logprobs_num": int(k_logprobs),
            "logprob_start_len": 0,
        }
        st, data = client.request_json("POST", f"{client.root_prefix}/generate", body=body)
        if st != 200:
            raise RuntimeError(f"SGLang /generate HTTP {st}: {data}")
        meta = data.get("meta_info") or {}
        in_lps = meta.get("input_token_logprobs") or []
        in_tops = meta.get("input_top_logprobs") or []
        n = len(token_ids)
        out: List[Optional[Tuple[Dict[int, float], Optional[float]]]] = [None] * n
        limit = min(len(in_lps), len(in_tops), n)
        for j in range(1, limit):
            id_map: Dict[int, float] = {}
            top_list = in_tops[j] or []
            for item in top_list:
                if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] is not None:
                    lp_val, tid = float(item[0]), int(item[1])
                    if math.isfinite(lp_val):
                        id_map[tid] = lp_val
            tlp = None
            in_item = in_lps[j]
            if isinstance(in_item, (list, tuple)) and len(in_item) >= 2 and in_item[0] is not None:
                tlp = float(in_item[0])
                if math.isfinite(tlp):
                    id_map.setdefault(int(in_item[1]), tlp)
            if id_map:
                out[j - 1] = (id_map, tlp)
        return out

    # Primary: vLLM / Hyperflare / SGLang OpenAI /v1/completions with prompt_logprobs
    body = {
        "model": model,
        "prompt": token_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": int(k_logprobs),
    }
    st, data = client.request_json("POST", f"{client.api_prefix}/completions", body=body)
    if st == 200 and isinstance(data, dict):
        choices = data.get("choices") or []
        plp = None
        if choices and isinstance(choices[0], dict):
            plp = choices[0].get("prompt_logprobs")
        if plp is None:
            plp = data.get("prompt_logprobs")
        if isinstance(plp, list) and len(plp) >= 2:
            return _parse_prompt_logprobs_vllm(plp, token_ids)

    # Fallback: OpenAI echo=True + logprobs=K + return_tokens_as_token_ids=True
    fb_body = {
        "model": model,
        "prompt": token_ids,
        "max_tokens": 0,
        "temperature": 0.0,
        "echo": True,
        "logprobs": int(k_logprobs),
        "return_tokens_as_token_ids": True,
    }
    st2, data2 = client.request_json("POST", f"{client.api_prefix}/completions", body=fb_body)
    if st2 == 200 and isinstance(data2, dict):
        choices2 = data2.get("choices") or []
        if choices2 and isinstance(choices2[0], dict):
            lp_obj = choices2[0].get("logprobs")
            if isinstance(lp_obj, dict) and lp_obj.get("top_logprobs"):
                return _parse_echo_logprobs_openai(lp_obj, token_ids)
    raise RuntimeError(
        f"Server failed to return prompt logprobs. Primary HTTP {st}: {str(data)[:300]} | "
        f"Fallback(echo) HTTP {st2}: {str(data2)[:300]}"
    )


# ---------------------------------------------------------------------------
# Reference Extraction (`extract-ref`)
# ---------------------------------------------------------------------------


def _pack_ref_rows(
    records: List[Dict[str, Any]],
    per_conv_maps: List[List[Optional[Tuple[Dict[int, float], Optional[float]]]]],
    k_cap: int,
    cum_stop: float,
    role_scope: str,
) -> Dict[str, np.ndarray]:
    """Pack per-conversation prompt logprobs into basalt-quality-v2 compatible tensors + target_lp."""
    tokens_list: List[np.ndarray] = []
    roles_list: List[np.ndarray] = []
    conv_off: List[int] = [0]
    row_len: List[int] = []
    left_all: List[float] = []
    target_lp_all: List[float] = []
    tid_chunks: List[np.ndarray] = []
    tlp_chunks: List[np.ndarray] = []

    for rec, pos_maps in zip(records, per_conv_maps):
        ids = np.asarray(rec["token_ids"], dtype=np.int32)
        roles = np.asarray(rec["roles"], dtype=np.uint8)
        n = len(ids)
        tokens_list.append(ids)
        roles_list.append(roles)
        conv_off.append(conv_off[-1] + n)

        for i in range(n):
            want = (i + 1 < n) and (
                (roles[i + 1] == 1) if role_scope == "assistant" else (roles[i + 1] > 0)
            )
            if not want or i >= len(pos_maps) or pos_maps[i] is None:
                row_len.append(0)
                left_all.append(0.0)
                target_lp_all.append(float("nan"))
                continue
            id_map, tlp = pos_maps[i]
            target_id = int(ids[i + 1])
            if tlp is None:
                tlp = id_map.get(target_id, float("nan"))

            items = sorted(id_map.items(), key=lambda kv: (-kv[1], kv[0]))[:k_cap]
            keys = np.array([kv[0] for kv in items], dtype=np.int32)
            vals = np.array([kv[1] for kv in items], dtype=np.float64)
            probs = np.exp(vals)
            csum = np.cumsum(probs)
            cut = int(np.searchsorted(csum, cum_stop) + 1)
            cut = min(max(cut, 1), len(keys))

            tid_chunks.append(keys[:cut].astype(np.int32))
            tlp_chunks.append(vals[:cut].astype(np.float32))
            row_len.append(cut)
            left_all.append(max(0.0, 1.0 - float(csum[cut - 1])))
            target_lp_all.append(float(tlp))

    row_len_arr = np.asarray(row_len, dtype=np.int64)
    row_off = np.concatenate([[0], np.cumsum(row_len_arr)]).astype(np.int64)
    return {
        "tokens": np.concatenate(tokens_list).astype(np.int32),
        "roles": np.concatenate(roles_list).astype(np.uint8),
        "conv_off": np.asarray(conv_off, dtype=np.int64),
        "row_off": row_off,
        "topk_ids": np.concatenate(tid_chunks).astype(np.int32) if tid_chunks else np.zeros(0, dtype=np.int32),
        "topk_lp": np.concatenate(tlp_chunks).astype(np.float32) if tlp_chunks else np.zeros(0, dtype=np.float32),
        "leftover": np.asarray(left_all, dtype=np.float32),
        "target_lp": np.asarray(target_lp_all, dtype=np.float32),
    }


def cmd_extract_ref(args: argparse.Namespace) -> int:
    records = load_dataset_jsonl(args.dataset)
    if args.limit:
        records = records[: args.limit]
    t0 = time.perf_counter()

    per_conv_maps: List[List[Optional[Tuple[Dict[int, float], Optional[float]]]]] = [
        [] for _ in range(len(records))
    ]
    model_name = args.model

    if args.backend in ("openai", "sglang-native"):
        if not args.base_url:
            raise SystemExit("--base-url is required for --backend openai / sglang-native")
        client = SimpleHTTPClient(
            args.base_url, api_key=args.api_key, timeout=args.timeout, insecure=args.insecure
        )
        if not model_name and args.backend == "openai":
            model_name = client.detect_model()
        if not model_name:
            model_name = "unknown-bf16"

        def _fetch_one(idx: int) -> Tuple[int, List[Optional[Tuple[Dict[int, float], Optional[float]]]]]:
            return idx, fetch_prompt_logprobs_openai(
                client, model_name, records[idx]["token_ids"], args.k_cap, backend=args.backend
            )

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            for idx, m in pool.map(_fetch_one, range(len(records))):
                per_conv_maps[idx] = m
                done += 1
                if done % 10 == 0 or done == len(records):
                    sys.stderr.write(
                        f"[extract-ref] {done}/{len(records)} convs ({time.perf_counter() - t0:.1f}s)\n"
                    )
                    sys.stderr.flush()

    elif args.backend == "vllm-offline":
        if not args.model:
            raise SystemExit("--model <checkpoint_dir_or_repo> is required for --backend vllm-offline")
        from vllm import LLM, SamplingParams  # type: ignore

        kw: Dict[str, Any] = {
            "dtype": args.dtype,
            "max_model_len": args.max_model_len,
            "max_num_seqs": 32,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enable_prefix_caching": False,
            "max_logprobs": args.k_cap,
            "trust_remote_code": True,
            "seed": 0,
        }
        if args.engram_cpu_offload:
            kw["engram_config"] = {"cpu_offload": True}
        if args.language_model_only:
            kw["language_model_only"] = True
            kw["skip_mm_profiling"] = True
        if args.cpu_offload_gb > 0:
            kw["cpu_offload_gb"] = args.cpu_offload_gb

        llm = LLM(args.model, **kw)
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=args.k_cap, detokenize=False)
        prompts = [{"prompt_token_ids": r["token_ids"]} for r in records]
        outs = llm.generate(prompts, sp)
        for idx, (rec, out_obj) in enumerate(zip(records, outs)):
            n = len(rec["token_ids"])
            pos_list: List[Optional[Tuple[Dict[int, float], Optional[float]]]] = [None] * n
            plp = out_obj.prompt_logprobs or []
            for j in range(1, min(len(plp), n)):
                d = plp[j]
                if not d:
                    continue
                id_map = {int(tid): float(lp_obj.logprob) for tid, lp_obj in d.items() if math.isfinite(lp_obj.logprob)}
                tlp = id_map.get(int(rec["token_ids"][j]))
                pos_list[j - 1] = (id_map, tlp)
            per_conv_maps[idx] = pos_list
    else:
        raise SystemExit(f"Unsupported extract-ref backend: {args.backend}")

    tensors = _pack_ref_rows(records, per_conv_maps, args.k_cap, args.cum_stop, args.role_scope)
    elapsed = time.perf_counter() - t0
    meta = {
        "format": "basalt-quality-v2-reference",
        "kl_eval_version": KL_EVAL_VERSION,
        "model": str(model_name),
        "backend": args.backend,
        "dataset_path": os.path.basename(args.dataset),
        "k_cap": str(args.k_cap),
        "cum_stop": str(args.cum_stop),
        "role_scope": args.role_scope,
        "n_convs": str(len(records)),
        "ids": json.dumps([r.get("id", f"conv_{i}") for i, r in enumerate(records)]),
        "langs": json.dumps([r.get("lang", "unknown") for r in records]),
        "source_configs": json.dumps([r.get("source_config", "") for r in records]),
        "source_splits": json.dumps([r.get("source_split", "") for r in records]),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extract_seconds": f"{elapsed:.1f}",
    }
    save_reference(args.output, tensors, meta)

    rl = np.diff(tensors["row_off"])
    scored = int((rl > 0).sum())
    asst_scored = int(((rl > 0) & (np.r_[tensors["roles"][1:], 0] == 1)).sum())
    mean_k = float(len(tensors["topk_ids"]) / max(1, scored))
    mean_cov = float(1.0 - tensors["leftover"][rl > 0].mean()) * 100.0 if scored else 0.0
    print(
        f"Saved BF16 reference to {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB)\n"
        f"  convs={len(records)} total_tokens={len(tensors['tokens'])} scored_rows={scored} "
        f"(assistant={asst_scored}) mean_k={mean_k:.1f} ref_topk_coverage={mean_cov:.4f}% time={elapsed:.1f}s"
    )
    return 0


# ---------------------------------------------------------------------------
# Core Exact & Bounded KL Divergence Scoring Engine
# ---------------------------------------------------------------------------


def _kl_bucket(p_tail: float, q_tail: float) -> float:
    if p_tail <= EPS_P:
        return 0.0
    return p_tail * math.log(p_tail / max(q_tail, EPS_TAIL))


def score_row_full_projection(
    ref_ids: np.ndarray,
    ref_lp: np.ndarray,
    ref_left: float,
    ref_target_lp: float,
    tgt_lp_at_ref: np.ndarray,
    tgt_left: float,
    tgt_target_lp: float,
    tgt_top5: Sequence[int],
) -> Dict[str, float]:
    """Exact KL scoring when target provides full-vocab logprobs projected onto all ref_ids."""
    rlp = ref_lp.astype(np.float64)
    tlp = tgt_lp_at_ref.astype(np.float64)
    p = np.exp(rlp)
    p_sum = float(p.sum())
    kl_core = float(np.sum(p * (rlp - tlp)))
    kl_val = max(0.0, kl_core + _kl_bucket(max(0.0, float(ref_left)), max(EPS_TAIL, float(tgt_left))))

    top1_q = int(tgt_top5[0]) if len(tgt_top5) > 0 else -1
    top1_p = int(ref_ids[0])
    # Exact tie handling (e.g. multiple tokens with identical float32 logprob == ref_lp[0])
    top1_tied = False
    if top1_q != top1_p and top1_q >= 0:
        matches = np.nonzero(ref_ids == top1_q)[0]
        if len(matches) > 0 and abs(float(rlp[matches[0]]) - float(rlp[0])) <= 1e-5:
            top1_tied = True
    ref_top5 = ref_ids[: min(5, len(ref_ids))]
    csum = np.cumsum(p)
    nuc_k = min(len(ref_ids), int(np.searchsorted(csum, 0.95) + 1))
    top1_in_p95 = 1.0 if top1_q in ref_ids[: max(1, nuc_k)] else 0.0
    t5_set = set(int(x) for x in tgt_top5[:5] if int(x) >= 0)
    r5_set = set(int(x) for x in ref_top5)
    t5_overlap = len(t5_set & r5_set) / max(1, len(r5_set))

    return {
        "kl_lower": kl_val,
        "kl_est": kl_val,
        "ref_mass": min(1.0, p_sum),
        "matched_mass": min(1.0, p_sum),
        "missing_frac": 0.0,
        "top1_agree": 1.0 if (top1_q == top1_p or top1_tied) else 0.0,
        "top5_agree": 1.0 if top1_q in r5_set else 0.0,
        "top5_overlap": t5_overlap,
        "same_top_p95": top1_in_p95,
        "ref_nll": -float(ref_target_lp) if math.isfinite(ref_target_lp) else float("nan"),
        "tgt_nll": -float(tgt_target_lp) if math.isfinite(tgt_target_lp) else float("nan"),
    }


def score_row_sparse_topk(
    ref_ids: np.ndarray,
    ref_lp: np.ndarray,
    ref_left: float,
    ref_target_lp: float,
    tgt_map: Dict[int, float],
    tgt_target_lp: Optional[float],
) -> Dict[str, float]:
    """
    Mathematically airtight Top-K KL scoring when target returns its own top-K logprobs.
    Computes:
      - kl_lower: exact DPI-guaranteed lower bound on matched support M + coarse tail bucket (always >= 0)
      - kl_est:   floor-imputed KL on missing ref ids U = S \\ T using sharpest admissible q_floor
      - exact ground-truth NLL/PPL, Top-1, Top-5, Same-Top-P95, and exact probability coverage stats.
    """
    rlp = ref_lp.astype(np.float64)
    p = np.exp(rlp)
    p_ref_sum = float(p.sum())

    # Sort target top-K descending to extract exact top-5 and q_min / q_unreturned
    sorted_t = sorted(tgt_map.items(), key=lambda kv: (-kv[1], kv[0]))
    tgt_top5 = [int(tid) for tid, _ in sorted_t[:5]]
    q_min = math.exp(sorted_t[-1][1]) if sorted_t else EPS_TAIL
    q_all_sum = sum(math.exp(v) for _, v in sorted_t)
    q_unreturned = max(EPS_TAIL, 1.0 - q_all_sum)

    matched_mask = np.zeros(len(ref_ids), dtype=bool)
    tgt_lp_matched = np.empty(len(ref_ids), dtype=np.float64)
    for idx, tid in enumerate(ref_ids):
        v = tgt_map.get(int(tid))
        if v is not None:
            matched_mask[idx] = True
            tgt_lp_matched[idx] = float(v)

    p_m = p[matched_mask]
    rlp_m = rlp[matched_mask]
    tlp_m = tgt_lp_matched[matched_mask]
    q_m = np.exp(tlp_m)

    p_matched_sum = float(p_m.sum())
    q_matched_sum = float(q_m.sum())

    # 1. Exact DPI lower bound: partition V into M_t and (V \ M_t)
    p_rest = max(0.0, 1.0 - p_matched_sum)
    q_rest = max(EPS_TAIL, 1.0 - q_matched_sum)
    kl_matched = float(np.sum(p_m * (rlp_m - tlp_m)))
    kl_lower = max(0.0, kl_matched + _kl_bucket(p_rest, q_rest))

    # 2. Floor-imputed estimate on unmatched U_t = S_t \ T_t
    n_missing = int((~matched_mask).sum())
    if n_missing == 0:
        q_tail = max(EPS_TAIL, 1.0 - q_matched_sum)
        kl_est = max(0.0, kl_matched + _kl_bucket(max(0.0, float(ref_left)), q_tail))
    else:
        q_floor = max(EPS_TAIL, min(q_min, q_unreturned / float(n_missing)))
        lp_floor = math.log(q_floor)
        p_u = p[~matched_mask]
        rlp_u = rlp[~matched_mask]
        kl_u = float(np.sum(p_u * (rlp_u - lp_floor)))
        q_tail_est = max(EPS_TAIL, 1.0 - q_matched_sum - n_missing * q_floor)
        kl_est = max(kl_lower, kl_matched + kl_u + _kl_bucket(max(0.0, float(ref_left)), q_tail_est))

    top1_q = tgt_top5[0] if tgt_top5 else -1
    top1_p = int(ref_ids[0])
    top1_tied = False
    if top1_q != top1_p and top1_q >= 0:
        matches = np.nonzero(ref_ids == top1_q)[0]
        if len(matches) > 0 and abs(float(rlp[matches[0]]) - float(rlp[0])) <= 1e-5:
            top1_tied = True
    ref_top5 = ref_ids[: min(5, len(ref_ids))]
    csum = np.cumsum(p)
    nuc_k = min(len(ref_ids), int(np.searchsorted(csum, 0.95) + 1))
    top1_in_p95 = 1.0 if top1_q in ref_ids[: max(1, nuc_k)] else 0.0
    r5_set = set(int(x) for x in ref_top5)
    t5_set = set(tgt_top5)
    t5_overlap = len(t5_set & r5_set) / max(1, len(r5_set))

    tlp_y = float(tgt_target_lp) if (tgt_target_lp is not None and math.isfinite(tgt_target_lp)) else float("nan")
    return {
        "kl_lower": kl_lower,
        "kl_est": kl_est,
        "ref_mass": min(1.0, p_ref_sum),
        "matched_mass": min(1.0, p_matched_sum),
        "missing_frac": n_missing / max(1, len(ref_ids)),
        "top1_agree": 1.0 if (top1_q == top1_p or top1_tied) else 0.0,
        "top5_agree": 1.0 if top1_q in r5_set else 0.0,
        "top5_overlap": t5_overlap,
        "same_top_p95": top1_in_p95,
        "ref_nll": -float(ref_target_lp) if math.isfinite(ref_target_lp) else float("nan"),
        "tgt_nll": -tlp_y if math.isfinite(tlp_y) else float("nan"),
    }


def _bootstrap_conv_se(
    values: np.ndarray, conv_ids: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Optional[float]:
    """Conversation-level cluster bootstrap standard error (accounts for intra-conversation correlation)."""
    uniq = np.unique(conv_ids)
    if len(uniq) < 2:
        return None
    sums = np.array([values[conv_ids == c].sum() for c in uniq], dtype=np.float64)
    cnts = np.array([(conv_ids == c).sum() for c in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_means = sums[idx].sum(axis=1) / np.maximum(1.0, cnts[idx].sum(axis=1))
    return float(np.std(boot_means, ddof=1))


def summarize_slice(
    row_results: List[Dict[str, float]],
    conv_ids: np.ndarray,
    mask: np.ndarray,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    idxs = np.nonzero(mask)[0]
    if len(idxs) == 0:
        return {"n_tokens": 0, "n_convs": 0}

    def arr(key: str) -> np.ndarray:
        return np.array([row_results[i][key] for i in idxs], dtype=np.float64)

    kl_lo = arr("kl_lower")
    kl_es = arr("kl_est")
    cids = conv_ids[idxs]
    ref_nll = arr("ref_nll")
    tgt_nll = arr("tgt_nll")
    valid_nll = np.isfinite(ref_nll) & np.isfinite(tgt_nll)

    nll_r = float(ref_nll[valid_nll].mean()) if valid_nll.any() else None
    nll_t = float(tgt_nll[valid_nll].mean()) if valid_nll.any() else None
    ppl_r = math.exp(min(nll_r, 50.0)) if nll_r is not None else None
    ppl_t = math.exp(min(nll_t, 50.0)) if nll_t is not None else None

    se_lo = _bootstrap_conv_se(kl_lo, cids, n_boot=n_boot)
    se_es = _bootstrap_conv_se(kl_es, cids, n_boot=n_boot)

    return {
        "n_tokens": int(len(idxs)),
        "n_convs": int(len(np.unique(cids))),
        "kl_mean": round(float(kl_es.mean()), 6),
        "kl_se": round(se_es, 6) if se_es is not None else None,
        "kl_lower_mean": round(float(kl_lo.mean()), 6),
        "kl_lower_se": round(se_lo, 6) if se_lo is not None else None,
        "kl_median": round(float(np.median(kl_es)), 6),
        "kl_p95": round(float(np.percentile(kl_es, 95)), 6),
        "kl_p99": round(float(np.percentile(kl_es, 99)), 6),
        "kl_max": round(float(kl_es.max()), 6),
        "nll_ref": round(nll_r, 6) if nll_r is not None else None,
        "nll_tgt": round(nll_t, 6) if nll_t is not None else None,
        "delta_nll": round(nll_t - nll_r, 6) if (nll_r is not None and nll_t is not None) else None,
        "ppl_ref": round(ppl_r, 4) if ppl_r is not None else None,
        "ppl_tgt": round(ppl_t, 4) if ppl_t is not None else None,
        "delta_ppl": round(ppl_t - ppl_r, 4) if (ppl_r is not None and ppl_t is not None) else None,
        "ppl_ratio": round(ppl_t / ppl_r, 5) if (ppl_r and ppl_t is not None) else None,
        "top1_agree_pct": round(float(arr("top1_agree").mean()) * 100.0, 2),
        "top5_agree_pct": round(float(arr("top5_agree").mean()) * 100.0, 2),
        "top5_overlap_pct": round(float(arr("top5_overlap").mean()) * 100.0, 2),
        "same_top_p95_pct": round(float(arr("same_top_p95").mean()) * 100.0, 2),
        "ref_coverage_pct": round(float(arr("ref_mass").mean()) * 100.0, 4),
        "matched_mass_pct": round(float(arr("matched_mass").mean()) * 100.0, 4),
        "missing_ref_ids_pct": round(float(arr("missing_frac").mean()) * 100.0, 3),
    }


def build_report(
    *,
    tag: str,
    target_model: str,
    engine_mode: str,
    ref_path: str,
    ref_meta: Dict[str, Any],
    row_results: List[Dict[str, float]],
    row_conv_ids: np.ndarray,
    row_target_roles: np.ndarray,
    elapsed_s: float,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    langs = ref_meta.get("langs") or []
    splits = ref_meta.get("source_splits") or []
    n_rows = len(row_results)
    row_langs = np.array([langs[c] if c < len(langs) else "unknown" for c in row_conv_ids])
    row_splits = np.array([splits[c] if c < len(splits) else "unknown" for c in row_conv_ids])

    is_asst = row_target_roles == 1
    is_any = row_target_roles > 0

    slices: Dict[str, Any] = {
        "all": summarize_slice(row_results, row_conv_ids, is_asst),
        "zh": summarize_slice(row_results, row_conv_ids, is_asst & (row_langs == "zh")),
        "en": summarize_slice(row_results, row_conv_ids, is_asst & (row_langs == "en")),
        "think": summarize_slice(row_results, row_conv_ids, is_asst & (row_splits == "think")),
        "no_think": summarize_slice(row_results, row_conv_ids, is_asst & (row_splits == "no_think")),
    }
    if int((row_target_roles == 2).sum()) > 0:
        slices["full_seq"] = summarize_slice(row_results, row_conv_ids, is_any)
        slices["full_seq_zh"] = summarize_slice(row_results, row_conv_ids, is_any & (row_langs == "zh"))
        slices["full_seq_en"] = summarize_slice(row_results, row_conv_ids, is_any & (row_langs == "en"))

    # Per-conversation mean assistant KL for anomaly auditing
    per_conv = []
    kl_arr = np.array([r["kl_est"] for r in row_results], dtype=np.float64)
    for c in sorted(set(int(x) for x in row_conv_ids.tolist())):
        m_asst = is_asst & (row_conv_ids == c)
        m_all = is_any & (row_conv_ids == c)
        per_conv.append(
            {
                "conv": c,
                "lang": langs[c] if c < len(langs) else "unknown",
                "split": splits[c] if c < len(splits) else "unknown",
                "asst_tokens": int(m_asst.sum()),
                "asst_kl": round(float(kl_arr[m_asst].mean()), 6) if m_asst.any() else None,
                "full_kl": round(float(kl_arr[m_all].mean()), 6) if m_all.any() else None,
            }
        )

    return {
        "kl_eval_version": KL_EVAL_VERSION,
        "metadata": {
            "tag": tag,
            "target_model": target_model,
            "engine_mode": engine_mode,
            "ref_path": os.path.basename(ref_path),
            "ref_model": ref_meta.get("model", "unknown"),
            "ref_k_cap": ref_meta.get("k_cap"),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_s": round(elapsed_s, 2),
            "total_scored_rows": n_rows,
            **(extra_meta or {}),
        },
        "slices": slices,
        "per_conv": per_conv,
    }


# ---------------------------------------------------------------------------
# Reference Row Iterator Helper
# ---------------------------------------------------------------------------


def _select_ref_rows(
    tensors: Dict[str, np.ndarray],
    role_filter: str,
    limit_convs: Optional[int] = None,
) -> Tuple[List[int], List[np.ndarray]]:
    """Return (conv_indices, list_of_global_row_indices_per_conv)."""
    conv_off = tensors["conv_off"]
    row_off = tensors["row_off"]
    roles = tensors["roles"]
    rl = np.diff(row_off)
    n_convs = len(conv_off) - 1
    if limit_convs:
        n_convs = min(n_convs, limit_convs)

    conv_indices: List[int] = []
    conv_rows: List[np.ndarray] = []
    for c in range(n_convs):
        a, b = int(conv_off[c]), int(conv_off[c + 1])
        pos = np.arange(a, b, dtype=np.int64)
        has_ref = rl[pos] > 0
        valid_next = (pos + 1) < b
        next_roles = np.zeros_like(pos, dtype=np.uint8)
        next_roles[valid_next] = roles[pos[valid_next] + 1]
        if role_filter == "assistant":
            sel = has_ref & (next_roles == 1)
        else:
            sel = has_ref & (next_roles > 0)
        conv_indices.append(c)
        conv_rows.append(pos[sel])
    return conv_indices, conv_rows


# ---------------------------------------------------------------------------
# Subcommand: `eval-openai` (vLLM / SGLang / Hyperflare)
# ---------------------------------------------------------------------------


def cmd_eval_openai(args: argparse.Namespace) -> int:
    tensors, ref_meta = load_reference(args.ref)
    conv_off = tensors["conv_off"]
    row_off = tensors["row_off"]
    tokens = tensors["tokens"]
    roles = tensors["roles"]
    topk_ids = tensors["topk_ids"]
    topk_lp = tensors["topk_lp"]
    leftover = tensors["leftover"]
    target_lp_ref = tensors.get("target_lp")

    client = SimpleHTTPClient(
        args.base_url, api_key=args.api_key, timeout=args.timeout, insecure=args.insecure
    )
    model = args.model or (client.detect_model() if args.backend == "openai" else None) or args.tag
    conv_indices, conv_rows = _select_ref_rows(tensors, args.role, args.limit)

    t0 = time.perf_counter()
    per_conv_maps: Dict[int, List[Optional[Tuple[Dict[int, float], Optional[float]]]]] = {}

    def _eval_conv(c: int) -> Tuple[int, List[Optional[Tuple[Dict[int, float], Optional[float]]]]]:
        a, b = int(conv_off[c]), int(conv_off[c + 1])
        c_toks = tokens[a:b].tolist()
        return c, fetch_prompt_logprobs_openai(client, model, c_toks, args.k_logprobs, backend=args.backend)

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        for c, res_map in pool.map(_eval_conv, conv_indices):
            per_conv_maps[c] = res_map
            done += 1
            if done % 10 == 0 or done == len(conv_indices):
                sys.stderr.write(
                    f"[eval-openai] {done}/{len(conv_indices)} convs ({time.perf_counter() - t0:.1f}s)\n"
                )
                sys.stderr.flush()

    row_results: List[Dict[str, float]] = []
    row_cids: List[int] = []
    row_roles: List[int] = []

    for c, g_rows in zip(conv_indices, conv_rows):
        a = int(conv_off[c])
        pos_maps = per_conv_maps[c]
        for gi in g_rows:
            local_pos = int(gi - a)
            s0, s1 = int(row_off[gi]), int(row_off[gi + 1])
            r_ids = topk_ids[s0:s1]
            r_lp = topk_lp[s0:s1]
            r_left = float(leftover[gi])
            r_tlp = float(target_lp_ref[gi]) if target_lp_ref is not None else float("nan")
            pm = pos_maps[local_pos] if local_pos < len(pos_maps) else None
            if pm is None:
                continue
            t_map, t_tlp = pm
            if t_tlp is None:
                t_tlp = t_map.get(int(tokens[gi + 1]))
            row_results.append(score_row_sparse_topk(r_ids, r_lp, r_left, r_tlp, t_map, t_tlp))
            row_cids.append(c)
            row_roles.append(int(roles[gi + 1]))

    elapsed = time.perf_counter() - t0
    report = build_report(
        tag=args.tag,
        target_model=model,
        engine_mode=f"{args.backend}(K={args.k_logprobs})",
        ref_path=args.ref,
        ref_meta=ref_meta,
        row_results=row_results,
        row_conv_ids=np.asarray(row_cids, dtype=np.int64),
        row_target_roles=np.asarray(row_roles, dtype=np.uint8),
        elapsed_s=elapsed,
        extra_meta={"base_url": args.base_url, "k_logprobs": args.k_logprobs, "role_filter": args.role},
    )
    return _emit_report(report, args.output, args.markdown_output)


# ---------------------------------------------------------------------------
# Subcommand: `eval-basalt` (Basalt native `basalt --serve --ppl-out`)
# ---------------------------------------------------------------------------


def _parse_basalt_conv_rows(
    raw_bytes: bytes,
    score_top: int,
    vocab_size: int,
) -> Dict[int, Tuple[int, Any, Optional[float]]]:
    """Parse one conversation's slice from Basalt `--ppl-out` (text top-K or binary full-vocab)."""
    recs: Dict[int, Tuple[int, Any, Optional[float]]] = {}
    if score_top > 0:
        for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
            w = line.split()
            if len(w) < 4:
                continue
            pos = int(w[0])
            target = int(w[1])
            lp_target = float(w[2])
            id_map = {int(tok.split(":")[0]): float(tok.split(":")[1]) for tok in w[4:] if ":" in tok}
            recs[pos] = (target, id_map, lp_target)
    else:
        stride = 8 + 4 + vocab_size * 4
        if len(raw_bytes) % stride != 0:
            raise RuntimeError(f"Basalt binary ppl-out size {len(raw_bytes)} not multiple of stride {stride}")
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        for r in range(len(raw_bytes) // stride):
            sl = buf[r * stride : (r + 1) * stride]
            pos = int(sl[:8].view(np.int64)[0])
            target = int(sl[8:12].view(np.int32)[0])
            lps = sl[12:].view(np.float32).copy()
            lp_target = float(lps[target]) if 0 <= target < vocab_size else float("nan")
            recs[pos] = (target, lps, lp_target)
    return recs


def cmd_eval_basalt(args: argparse.Namespace) -> int:
    if args.score_top == 0 and not args.vocab_size:
        raise SystemExit("--vocab-size (e.g. 248077 for Qwen4) is required when --score-top 0 (binary full-vocab)")

    tensors, ref_meta = load_reference(args.ref)
    conv_off = tensors["conv_off"]
    row_off = tensors["row_off"]
    tokens = tensors["tokens"]
    roles = tensors["roles"]
    topk_ids = tensors["topk_ids"]
    topk_lp = tensors["topk_lp"]
    leftover = tensors["leftover"]
    target_lp_ref = tensors.get("target_lp")

    conv_indices, conv_rows = _select_ref_rows(tensors, args.role, args.limit)
    t0 = time.perf_counter()

    row_results: List[Dict[str, float]] = []
    row_cids: List[int] = []
    row_roles: List[int] = []

    with tempfile.TemporaryDirectory(prefix="kl_basalt_") as tmpdir:
        rows_file = os.path.join(tmpdir, "rows.dat")
        log_file = os.path.join(tmpdir, "basalt.log")
        cmd = [
            args.basalt_bin,
            "--serve",
            "--model",
            args.pack,
            "--gpu",
            str(args.gpu),
            "--max-context",
            str(args.max_context),
            "--prompt-cache",
            "0",
            "--ppl-out",
            rows_file,
        ]
        if args.extra_basalt_args:
            cmd.extend(args.extra_basalt_args.split())

        with open(log_file, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=lf,
                text=True,
                bufsize=1,
            )
            try:
                assert proc.stdout is not None and proc.stdin is not None
                for line in proc.stdout:
                    if line.startswith("READY"):
                        break
                else:
                    raise RuntimeError(f"basalt exited before READY; check {log_file}")

                prev_size = 0
                for idx_c, (c, g_rows) in enumerate(zip(conv_indices, conv_rows)):
                    if len(g_rows) == 0:
                        continue
                    a, b = int(conv_off[c]), int(conv_off[c + 1])
                    first_pos = int(g_rows[0] - a)
                    ids_csv = ",".join(str(x) for x in tokens[a:b].tolist())
                    proc.stdin.write(
                        f"GEN 1 score={first_pos} score_top={args.score_top} ppl_t={args.ppl_t} {ids_csv}\n"
                    )
                    proc.stdin.flush()
                    for line in proc.stdout:
                        if line.startswith("ERR"):
                            raise RuntimeError(f"basalt ERR on conv {c}: {line.strip()}")
                        if line.startswith("DONE"):
                            break
                    else:
                        raise RuntimeError(f"basalt exited prematurely on conv {c}")

                    cur_size = os.path.getsize(rows_file)
                    with open(rows_file, "rb") as rf:
                        rf.seek(prev_size)
                        chunk_bytes = rf.read(cur_size - prev_size)
                    prev_size = cur_size

                    recs = _parse_basalt_conv_rows(chunk_bytes, args.score_top, args.vocab_size or 0)
                    # Auto-detect whether Basalt `pos` is source index (local_pos) or target index (local_pos+1)
                    delta = 0
                    sample_gi = int(g_rows[0])
                    sample_local = sample_gi - a
                    if sample_local in recs and recs[sample_local][0] == int(tokens[sample_gi + 1]):
                        delta = 0
                    elif (sample_local + 1) in recs and recs[sample_local + 1][0] == int(tokens[sample_gi + 1]):
                        delta = 1

                    for gi in g_rows:
                        key = int(gi - a) + delta
                        if key not in recs:
                            continue
                        target_chk, data_obj, lp_tgt = recs[key]
                        if target_chk != int(tokens[gi + 1]):
                            raise RuntimeError(
                                f"Token alignment mismatch conv={c} pos={key}: basalt={target_chk} ref={int(tokens[gi + 1])}"
                            )
                        s0, s1 = int(row_off[gi]), int(row_off[gi + 1])
                        r_ids = topk_ids[s0:s1]
                        r_lp = topk_lp[s0:s1]
                        r_left = float(leftover[gi])
                        r_tlp = float(target_lp_ref[gi]) if target_lp_ref is not None else float("nan")
                        if args.score_top == 0:
                            lps_full: np.ndarray = data_obj
                            tgt_lp_at_ref = lps_full[r_ids]
                            tgt_left = max(0.0, 1.0 - float(np.exp(tgt_lp_at_ref.astype(np.float64)).sum()))
                            top5_ids = np.argpartition(-lps_full, 5)[:5]
                            top5_ids = top5_ids[np.argsort(-lps_full[top5_ids])]
                            row_results.append(
                                score_row_full_projection(
                                    r_ids, r_lp, r_left, r_tlp, tgt_lp_at_ref, tgt_left, float(lp_tgt), top5_ids.tolist()
                                )
                            )
                        else:
                            row_results.append(
                                score_row_sparse_topk(r_ids, r_lp, r_left, r_tlp, data_obj, lp_tgt)
                            )
                        row_cids.append(c)
                        row_roles.append(int(roles[gi + 1]))

                    if (idx_c + 1) % 10 == 0 or idx_c + 1 == len(conv_indices):
                        sys.stderr.write(
                            f"[eval-basalt] {idx_c + 1}/{len(conv_indices)} convs ({time.perf_counter() - t0:.1f}s)\n"
                        )
                        sys.stderr.flush()
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()

    elapsed = time.perf_counter() - t0
    mode_lbl = "basalt(full-vocab)" if args.score_top == 0 else f"basalt(top-{args.score_top})"
    report = build_report(
        tag=args.tag,
        target_model=os.path.basename(args.pack),
        engine_mode=mode_lbl,
        ref_path=args.ref,
        ref_meta=ref_meta,
        row_results=row_results,
        row_conv_ids=np.asarray(row_cids, dtype=np.int64),
        row_target_roles=np.asarray(row_roles, dtype=np.uint8),
        elapsed_s=elapsed,
        extra_meta={"pack": args.pack, "score_top": args.score_top, "role_filter": args.role},
    )
    return _emit_report(report, args.output, args.markdown_output)


# ---------------------------------------------------------------------------
# Subcommand: `eval-llama` (Exact full-vocab projection via llama_kl_project.cpp)
# ---------------------------------------------------------------------------


def _ensure_llama_project_bin(llama_dir: str, out_bin: str) -> str:
    if os.path.isfile(out_bin) and os.access(out_bin, os.X_OK):
        return out_bin
    cpp_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama_kl_project.cpp")
    if not os.path.isfile(cpp_src):
        raise RuntimeError(f"Missing {cpp_src} next to kl_eval.py")
    build_bin = os.path.join(llama_dir, "build", "bin")
    if not os.path.isdir(build_bin):
        build_bin = os.path.join(llama_dir, "build")
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-fopenmp",
        cpp_src,
        f"-I{os.path.join(llama_dir, 'include')}",
        f"-I{os.path.join(llama_dir, 'ggml', 'include')}",
        f"-L{build_bin}",
        f"-Wl,-rpath,{build_bin}",
        "-lllama",
        "-lggml",
        "-o",
        out_bin,
    ]
    sys.stderr.write(f"[eval-llama] Compiling llama_kl_project: {' '.join(cmd)}\n")
    sys.stderr.flush()
    subprocess.run(cmd, check=True)
    return out_bin


def cmd_eval_llama(args: argparse.Namespace) -> int:
    tensors, ref_meta = load_reference(args.ref)
    conv_off = tensors["conv_off"]
    row_off = tensors["row_off"]
    tokens = tensors["tokens"]
    roles = tensors["roles"]
    topk_ids = tensors["topk_ids"]
    topk_lp = tensors["topk_lp"]
    leftover = tensors["leftover"]
    target_lp_ref = tensors.get("target_lp")

    conv_indices, conv_rows = _select_ref_rows(tensors, args.role, args.limit)
    t0 = time.perf_counter()

    if args.llama_project_bin:
        bin_path = args.llama_project_bin
    else:
        if not args.llama_dir:
            raise SystemExit("Provide either --llama-dir or --llama-project-bin")
        default_bin = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama_kl_project")
        bin_path = _ensure_llama_project_bin(args.llama_dir, default_bin)

    with tempfile.TemporaryDirectory(prefix="kl_llama_") as tmpdir:
        req_bin = os.path.join(tmpdir, "req.bin")
        out_bin = os.path.join(tmpdir, "out.bin")

        # Write binary request matching llama_kl_project.cpp
        with open(req_bin, "wb") as f:
            f.write(struct.pack("<i", len(conv_indices)))
            for c, g_rows in zip(conv_indices, conv_rows):
                a, b = int(conv_off[c]), int(conv_off[c + 1])
                c_toks = tokens[a:b].astype(np.int32)
                f.write(struct.pack("<i", len(c_toks)))
                f.write(c_toks.tobytes())
                f.write(struct.pack("<i", len(g_rows)))
                for gi in g_rows:
                    s0, s1 = int(row_off[gi]), int(row_off[gi + 1])
                    r_ids = topk_ids[s0:s1].astype(np.int32)
                    f.write(struct.pack("<iii", int(gi - a), int(tokens[gi + 1]), len(r_ids)))
                    f.write(r_ids.tobytes())

        run_cmd = [bin_path, args.gguf, req_bin, out_bin, str(args.ngl), str(args.ubatch)]
        sys.stderr.write(f"[eval-llama] Running: {' '.join(run_cmd)}\n")
        sys.stderr.flush()
        subprocess.run(run_cmd, check=True)

        # Read exact full-vocab projection output
        raw = open(out_bin, "rb").read()
        offset = 0
        row_results: List[Dict[str, float]] = []
        row_cids: List[int] = []
        row_roles: List[int] = []

        for c, g_rows in zip(conv_indices, conv_rows):
            for gi in g_rows:
                s0, s1 = int(row_off[gi]), int(row_off[gi + 1])
                k = s1 - s0
                r_ids = topk_ids[s0:s1]
                r_lp = topk_lp[s0:s1]
                r_left = float(leftover[gi])
                r_tlp = float(target_lp_ref[gi]) if target_lp_ref is not None else float("nan")

                lp_bytes = 4 * k
                tgt_lp_arr = np.frombuffer(raw, dtype=np.float32, count=k, offset=offset)
                offset += lp_bytes
                tgt_left, tgt_tlp = struct.unpack_from("<ff", raw, offset)
                offset += 8
                top5 = list(struct.unpack_from("<5i", raw, offset))
                offset += 20

                row_results.append(
                    score_row_full_projection(r_ids, r_lp, r_left, r_tlp, tgt_lp_arr, tgt_left, tgt_tlp, top5)
                )
                row_cids.append(c)
                row_roles.append(int(roles[gi + 1]))

        if offset != len(raw):
            raise RuntimeError(f"llama_kl_project output size mismatch: read {offset} != file {len(raw)}")

    elapsed = time.perf_counter() - t0
    report = build_report(
        tag=args.tag,
        target_model=os.path.basename(args.gguf),
        engine_mode="llama.cpp(full-vocab)",
        ref_path=args.ref,
        ref_meta=ref_meta,
        row_results=row_results,
        row_conv_ids=np.asarray(row_cids, dtype=np.int64),
        row_target_roles=np.asarray(row_roles, dtype=np.uint8),
        elapsed_s=elapsed,
        extra_meta={"gguf": args.gguf, "ngl": args.ngl, "ubatch": args.ubatch, "role_filter": args.role},
    )
    return _emit_report(report, args.output, args.markdown_output)


# ---------------------------------------------------------------------------
# Markdown Formatting & `compare` Subcommand
# ---------------------------------------------------------------------------


def _f(v: Optional[float], d: int = 4, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    return f"{v:.{d}f}{suffix}"


def _kl_with_se(sl: Dict[str, Any]) -> str:
    if not sl or sl.get("n_tokens", 0) == 0:
        return "-"
    kl = sl.get("kl_mean")
    se = sl.get("kl_se")
    if kl is None:
        return "-"
    return f"{kl:.5f} ± {se:.5f}" if se is not None else f"{kl:.5f}"


def render_single_markdown(report: Dict[str, Any]) -> str:
    meta = report.get("metadata", {})
    slices = report.get("slices", {})
    lines = [
        f"# KL Divergence Report: `{meta.get('tag')}` vs `{meta.get('ref_model')}`",
        "",
        f"- **Target**: `{meta.get('target_model')}` | **Engine Mode**: `{meta.get('engine_mode')}`",
        f"- **Reference**: `{meta.get('ref_path')}` (`k_cap={meta.get('ref_k_cap')}`) | **Elapsed**: `{meta.get('elapsed_s')}s`",
        "",
        "| Slice | Tokens (Convs) | Mean KL (est ± SE) | KL Lower | Median / P95 / P99 | PPL (Ref -> Tgt, ΔPPL) | ΔNLL | Top-1 % | Top-5 % | TopP95 % | Ref/Match Cov |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("all", "zh", "en", "think", "no_think", "full_seq"):
        sl = slices.get(key)
        if not sl or sl.get("n_tokens", 0) == 0:
            continue
        ppl_cell = (
            f"{_f(sl.get('ppl_ref'), 3)} -> {_f(sl.get('ppl_tgt'), 3)} ({sl['delta_ppl']:+.3f})"
            if sl.get("delta_ppl") is not None
            else "-"
        )
        cov_cell = f"{_f(sl.get('ref_coverage_pct'), 2)}% / {_f(sl.get('matched_mass_pct'), 2)}%"
        lines.append(
            f"| `{key}` | {sl['n_tokens']:,} ({sl['n_convs']}) | **{_kl_with_se(sl)}** | "
            f"{_f(sl.get('kl_lower_mean'), 5)} | "
            f"{_f(sl.get('kl_median'), 4)} / {_f(sl.get('kl_p95'), 4)} / {_f(sl.get('kl_p99'), 4)} | "
            f"{ppl_cell} | {sl['delta_nll']:+.5f}" if sl.get("delta_nll") is not None else
            f"| `{key}` | {sl['n_tokens']:,} ({sl['n_convs']}) | **{_kl_with_se(sl)}** | "
            f"{_f(sl.get('kl_lower_mean'), 5)} | "
            f"{_f(sl.get('kl_median'), 4)} / {_f(sl.get('kl_p95'), 4)} / {_f(sl.get('kl_p99'), 4)} | "
            f"{ppl_cell} | -"
        )
        lines[-1] += (
            f" | {_f(sl.get('top1_agree_pct'), 2)}% | {_f(sl.get('top5_agree_pct'), 2)}% | "
            f"{_f(sl.get('same_top_p95_pct'), 2)}% | {cov_cell} |"
        )
    return "\n".join(lines) + "\n"


def render_compare_markdown(reports: List[Dict[str, Any]]) -> str:
    ref_model = reports[0].get("metadata", {}).get("ref_model", "BF16")
    lines = [
        f"# Quantization KL Divergence Comparison vs `{ref_model}` (UltraData-SFT ZH + EN)",
        "",
        "| Model / Quant | Engine Mode | ZH KL | EN KL | Total KL (± SE) | Think KL | NoThink KL | PPL (ΔPPL) | ΔNLL | Top-1 % | Top-5 % | TopP95 % | P95 / P99 KL | Match Cov |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rep in reports:
        m = rep.get("metadata", {})
        sl = rep.get("slices", {})
        a = sl.get("all") or {}
        zh = sl.get("zh") or {}
        en = sl.get("en") or {}
        th = sl.get("think") or {}
        nt = sl.get("no_think") or {}
        ppl_str = (
            f"{a['ppl_tgt']:.3f} ({a['delta_ppl']:+.3f})"
            if a.get("ppl_tgt") is not None and a.get("delta_ppl") is not None
            else "-"
        )
        dnll_str = f"{a['delta_nll']:+.5f}" if a.get("delta_nll") is not None else "-"
        lines.append(
            f"| `{m.get('tag')}` | `{m.get('engine_mode')}` | "
            f"**{_f(zh.get('kl_mean'), 5)}** | **{_f(en.get('kl_mean'), 5)}** | "
            f"**{_kl_with_se(a)}** | {_f(th.get('kl_mean'), 5)} | {_f(nt.get('kl_mean'), 5)} | "
            f"{ppl_str} | {dnll_str} | {_f(a.get('top1_agree_pct'), 2)}% | "
            f"{_f(a.get('top5_agree_pct'), 2)}% | {_f(a.get('same_top_p95_pct'), 2)}% | "
            f"{_f(a.get('kl_p95'), 4)} / {_f(a.get('kl_p99'), 4)} | {_f(a.get('matched_mass_pct'), 2)}% |"
        )
    return "\n".join(lines) + "\n"


def _emit_report(report: Dict[str, Any], out_json: Optional[str], out_md: Optional[str]) -> int:
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    md = render_single_markdown(report)
    sys.stdout.write(md)
    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    reports = [json.load(open(p, "r", encoding="utf-8")) for p in args.files]
    if args.sort_by_kl:
        reports.sort(key=lambda r: (r.get("slices", {}).get("all", {}).get("kl_mean") or 1e9))
    md = render_compare_markdown(reports)
    sys.stdout.write(md)
    if args.markdown_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown_output)), exist_ok=True)
        with open(args.markdown_output, "w", encoding="utf-8") as f:
            f.write(md)
    return 0


# ---------------------------------------------------------------------------
# Built-In Mathematical & End-to-End Self-Test (`self-test`)
# ---------------------------------------------------------------------------


def cmd_self_test(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(1234)
    vocab = 512

    def log_softmax(x: np.ndarray) -> np.ndarray:
        m = x.max()
        return x - (m + math.log(float(np.exp(x - m).sum())))

    # 1. Exact analytic verification: identical logits -> KL == 0.000000; perturbed -> matches exact full-vocab KL
    exact_kls = []
    full_proj_kls = []
    sparse_lo_kls = []
    sparse_est_kls = []

    for _ in range(40):
        # Realistic peaked LLM logit distribution (1 dominant token + tail)
        logits_p = rng.normal(-4.0, 1.8, size=vocab)
        logits_p[rng.integers(0, vocab)] += rng.uniform(6.0, 11.0)
        logits_p[rng.integers(0, vocab)] += rng.uniform(3.0, 6.0)
        lp_p = log_softmax(logits_p)
        p = np.exp(lp_p)

        # Identical distribution check
        ord_p = np.argsort(-lp_p)[:64]
        ref_left = max(0.0, 1.0 - float(p[ord_p].sum()))
        target_id = int(ord_p[0])
        res_id_full = score_row_full_projection(
            ord_p.astype(np.int32), lp_p[ord_p].astype(np.float32), ref_left, float(lp_p[target_id]),
            lp_p[ord_p].astype(np.float32), ref_left, float(lp_p[target_id]), ord_p[:5].tolist()
        )
        assert abs(res_id_full["kl_est"]) < 1e-6, f"Identical full KL != 0: {res_id_full}"
        assert res_id_full["top1_agree"] == 1.0 and res_id_full["top5_agree"] == 1.0

        t_map_id = {int(i): float(lp_p[i]) for i in ord_p}
        res_id_sp = score_row_sparse_topk(
            ord_p.astype(np.int32), lp_p[ord_p].astype(np.float32), ref_left, float(lp_p[target_id]),
            t_map_id, float(lp_p[target_id])
        )
        assert abs(res_id_sp["kl_lower"]) < 1e-6 and abs(res_id_sp["kl_est"]) < 1e-6, res_id_sp

        # Perturbed distribution (simulating quantization noise)
        logits_q = logits_p + rng.normal(0.0, 0.25, size=vocab)
        lp_q = log_softmax(logits_q)
        exact_kl = float(np.sum(p * (lp_p - lp_q)))
        exact_kls.append(exact_kl)

        q = np.exp(lp_q)
        tgt_left = max(0.0, 1.0 - float(q[ord_p].sum()))
        ord_q = np.argsort(-lp_q)
        res_fp = score_row_full_projection(
            ord_p.astype(np.int32), lp_p[ord_p].astype(np.float32), ref_left, float(lp_p[target_id]),
            lp_q[ord_p].astype(np.float32), tgt_left, float(lp_q[target_id]), ord_q[:5].tolist()
        )
        full_proj_kls.append(res_fp["kl_est"])
        # DPI guarantee: bucketed full-projection KL <= exact KL (up to float32 rounding ~1e-5)
        assert res_fp["kl_est"] <= exact_kl + 1e-4, (res_fp["kl_est"], exact_kl)

        # Sparse top-64 target map
        t_map_q = {int(i): float(lp_q[i]) for i in ord_q[:64]}
        t_map_q[target_id] = float(lp_q[target_id])
        res_sp = score_row_sparse_topk(
            ord_p.astype(np.int32), lp_p[ord_p].astype(np.float32), ref_left, float(lp_p[target_id]),
            t_map_q, float(lp_q[target_id])
        )
        assert res_sp["kl_lower"] >= 0.0 and res_sp["kl_lower"] <= exact_kl + 1e-4
        assert res_sp["kl_est"] >= res_sp["kl_lower"] - 1e-9
        sparse_lo_kls.append(res_sp["kl_lower"])
        sparse_est_kls.append(res_sp["kl_est"])

    mean_ex = float(np.mean(exact_kls))
    mean_fp = float(np.mean(full_proj_kls))
    mean_lo = float(np.mean(sparse_lo_kls))
    mean_es = float(np.mean(sparse_est_kls))
    assert abs(mean_fp - mean_ex) < 0.005, f"Full projection KL diverged: {mean_fp} vs {mean_ex}"
    assert abs(mean_es - mean_ex) < 0.015, f"Sparse top-K KL diverged: {mean_es} vs {mean_ex}"
    print(
        f"[SELF-TEST MATH] PASS | identical_KL=0.000000 | "
        f"perturbed exact={mean_ex:.5f}, full_proj={mean_fp:.5f}, sparse_lo={mean_lo:.5f}, sparse_est={mean_es:.5f}"
    )

    # 2. End-to-end safetensors roundtrip + mock HTTP extract-ref + eval-openai + compare
    import http.server
    import threading

    with tempfile.TemporaryDirectory(prefix="kl_selftest_") as td:
        ds_path = os.path.join(td, "sample.jsonl")
        ref_path = os.path.join(td, "ref_bf16.safetensors" if HAS_SAFETENSORS else "ref_bf16.npz")
        out_bf16 = os.path.join(td, "eval_bf16.json")
        out_fp8 = os.path.join(td, "eval_fp8.json")
        out_fp4 = os.path.join(td, "eval_fp4.json")

        # 6 synthetic ZH+EN conversations (3 zh, 3 en; mix of think & no_think)
        convs = []
        for i in range(6):
            lang = "zh" if i < 3 else "en"
            split = "think" if (i % 2 == 0) else "no_think"
            tids = [10, 11, 12, 13] + [20 + (i * 10 + j) % 80 for j in range(12)]
            rls = [0, 2, 2, 2] + [1] * 12
            convs.append(
                {
                    "id": f"st_{lang}_{i}",
                    "lang": lang,
                    "source_config": "Code" if lang == "en" else "Chinese-general",
                    "source_split": split,
                    "token_ids": tids,
                    "roles": rls,
                }
            )
        with open(ds_path, "w", encoding="utf-8") as f:
            for c in convs:
                f.write(json.dumps(c) + "\n")

        # Deterministic synthetic distributions per (token_prefix_hash) with configurable noise_sigma
        def make_mock_server(noise_sigma: float):
            class H(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, *a):
                    return

                def do_GET(self):
                    if self.path == "/v1/models":
                        b = json.dumps({"data": [{"id": f"mock-sigma-{noise_sigma}"}]}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(b)))
                        self.end_headers()
                        self.wfile.write(b)
                        return
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self):
                    ln = int(self.headers.get("Content-Length", 0))
                    req = json.loads(self.rfile.read(ln).decode())
                    prompt_ids = req["prompt"]
                    k = int(req.get("prompt_logprobs", 32))
                    plp: List[Any] = [None]
                    for j in range(1, len(prompt_ids)):
                        seed_pos = sum((idx + 1) * int(t) for idx, t in enumerate(prompt_ids[:j])) % 100000
                        g = np.random.default_rng(seed_pos)
                        lg = g.normal(-4.0, 1.5, size=256)
                        lg[int(prompt_ids[j]) % 256] += 8.0
                        lg[(int(prompt_ids[j]) + 1) % 256] += 7.5
                        if noise_sigma > 0:
                            g2 = np.random.default_rng(seed_pos + int(noise_sigma * 10000))
                            lg = lg + g2.normal(0.0, noise_sigma, size=256)
                        lp = log_softmax(lg)
                        order = np.argsort(-lp)[:k]
                        d = {str(int(t)): {"logprob": float(lp[t]), "rank": r + 1} for r, t in enumerate(order)}
                        tid_j = int(prompt_ids[j])
                        if str(tid_j) not in d:
                            d[str(tid_j)] = {"logprob": float(lp[tid_j]), "rank": k + 1}
                        plp.append(d)
                    resp = {"choices": [{"index": 0, "text": "", "prompt_logprobs": plp}]}
                    b = json.dumps(resp).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return srv

        srv0 = make_mock_server(0.0)
        srv1 = make_mock_server(0.15)
        srv2 = make_mock_server(0.55)
        try:
            # Extract BF16 ref from srv0
            main([
                "extract-ref", "--dataset", ds_path, "--output", ref_path,
                "--backend", "openai", "--base-url", f"http://127.0.0.1:{srv0.server_address[1]}/v1",
                "--k-cap", "64", "--concurrency", "2",
            ])
            # Evaluate BF16 self-check, FP8 (sigma=0.15), FP4 (sigma=0.55)
            for srv, tag, out_p in (
                (srv0, "bf16-self", out_bf16),
                (srv1, "fp8-mock", out_fp8),
                (srv2, "fp4-mock", out_fp4),
            ):
                main([
                    "eval-openai", "--ref", ref_path, "--base-url", f"http://127.0.0.1:{srv.server_address[1]}/v1",
                    "--tag", tag, "--k-logprobs", "64", "--concurrency", "2", "--output", out_p,
                ])

            r0 = json.load(open(out_bf16))
            r1 = json.load(open(out_fp8))
            r2 = json.load(open(out_fp4))
            assert r0["slices"]["all"]["kl_mean"] < 1e-5, r0["slices"]["all"]
            assert r0["slices"]["zh"]["kl_mean"] < 1e-5 and r0["slices"]["en"]["kl_mean"] < 1e-5
            assert r0["slices"]["all"]["top1_agree_pct"] == 100.0
            assert 0.0 < r1["slices"]["all"]["kl_mean"] < r2["slices"]["all"]["kl_mean"]
            assert r1["slices"]["all"]["top1_agree_pct"] > r2["slices"]["all"]["top1_agree_pct"]

            print("\n[SELF-TEST COMPARE OUTPUT]")
            main(["compare", out_bf16, out_fp8, out_fp4])

            # 3. Verify Basalt text/binary row parsers & OpenAI echo fallback parser
            b_txt = b"3 42 -0.25 1.10 42:-0.25 7:-2.10\n"
            br_t = _parse_basalt_conv_rows(b_txt, score_top=2, vocab_size=0)
            assert br_t[3][0] == 42 and abs(br_t[3][1][42] + 0.25) < 1e-6
            b_lps = np.array([-3.0, -0.1, -2.5, -4.0], dtype=np.float32)
            b_bin = struct.pack("<qi", 5, 1) + b_lps.tobytes()
            br_b = _parse_basalt_conv_rows(b_bin, score_top=0, vocab_size=4)
            assert br_b[5][0] == 1 and abs(br_b[5][2] + 0.1) < 1e-5
            ep = _parse_echo_logprobs_openai(
                {"token_logprobs": [None, -0.3], "top_logprobs": [None, {"token_id:11": -0.3, "token_id:9": -1.8}]},
                [10, 11],
            )
            assert ep[0] is not None and abs(ep[0][0][11] + 0.3) < 1e-6 and abs(ep[0][1] + 0.3) < 1e-6
            print("[SELF-TEST PARSERS + E2E] ALL PASSED.")
        finally:
            for s in (srv0, srv1, srv2):
                s.shutdown()
                s.server_close()
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kl_eval.py",
        description="Exact & Top-K KL Divergence evaluation tool vs BF16 reference across vLLM/SGLang/llama.cpp/Basalt/Hyperflare.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # extract-ref
    er = sub.add_parser("extract-ref", help="Extract BF16 reference logprobs into a reusable .safetensors file")
    er.add_argument("--dataset", required=True, help="Pre-tokenized JSONL dataset (e.g. ultradata_sft_zh_en.jsonl)")
    er.add_argument("-o", "--output", required=True, help="Output .safetensors (or .npz) BF16 reference path")
    er.add_argument("--backend", choices=("openai", "vllm-offline", "sglang-native"), default="openai")
    er.add_argument("--base-url", help="Server base URL for openai / sglang-native backend")
    er.add_argument("--model", help="Model ID (auto-detected for openai) or HF/local checkpoint path for vllm-offline")
    er.add_argument("--k-cap", type=int, default=256, help="Max top-K logprobs stored per token")
    er.add_argument("--cum-stop", type=float, default=1.0 - 1e-6, help="Stop storing tokens once cum prob reaches this")
    er.add_argument("--role-scope", choices=("all", "assistant"), default="all", help="Store all tokens (recommended) or assistant-only")
    er.add_argument("--concurrency", type=int, default=4, help="Parallel requests for HTTP backends")
    er.add_argument("--limit", type=int, default=None, help="Optional max conversations to process")
    er.add_argument("--api-key", default=None)
    er.add_argument("--timeout", type=float, default=300.0)
    er.add_argument("--insecure", action="store_true")
    # vllm-offline specific options
    er.add_argument("--dtype", default="bfloat16")
    er.add_argument("--max-model-len", type=int, default=4096)
    er.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    er.add_argument("--engram-cpu-offload", action="store_true", help="Pass engram_config={'cpu_offload': True} for Qwen4 BF16")
    er.add_argument("--language-model-only", action="store_true", help="Drop vision tower in vLLM offline mode")
    er.add_argument("--cpu-offload-gb", type=float, default=0.0)
    er.set_defaults(func=cmd_extract_ref)

    # eval-openai
    eo = sub.add_parser("eval-openai", help="Evaluate OpenAI-compatible (vLLM/Hyperflare) or SGLang server vs BF16 ref")
    eo.add_argument("--ref", required=True, help="Saved BF16 reference .safetensors/.npz")
    eo.add_argument("--base-url", required=True, help="Target server URL (e.g. http://127.0.0.1:8710/v1)")
    eo.add_argument("--tag", required=True, help="Config label (e.g. vllm-fp8, vllm-nvfp4, sglang-fp8)")
    eo.add_argument("--model", default=None, help="Model ID (auto-detected via /v1/models if omitted)")
    eo.add_argument("--backend", choices=("openai", "sglang-native"), default="openai")
    eo.add_argument("--k-logprobs", type=int, default=256, help="Top-K prompt_logprobs requested from target server")
    eo.add_argument("--role", choices=("all", "assistant"), default="all", help="Score all stored rows (headline still reports assistant + full_seq)")
    eo.add_argument("--concurrency", type=int, default=4)
    eo.add_argument("--limit", type=int, default=None)
    eo.add_argument("--api-key", default=None)
    eo.add_argument("--timeout", type=float, default=300.0)
    eo.add_argument("--insecure", action="store_true")
    eo.add_argument("-o", "--output", default=None, help="Output JSON report path")
    eo.add_argument("--markdown-output", default=None, help="Optional Markdown summary path")
    eo.set_defaults(func=cmd_eval_openai)

    # eval-basalt
    eb = sub.add_parser("eval-basalt", help="Evaluate Basalt .basalt pack via native `basalt --serve --ppl-out`")
    eb.add_argument("--ref", required=True, help="Saved BF16 reference .safetensors/.npz")
    eb.add_argument("--pack", required=True, help="Path to .basalt model pack")
    eb.add_argument("--tag", required=True, help="Config label (e.g. basalt-fp4-fp8kv)")
    eb.add_argument("--basalt-bin", default="/content/qwen4-deploy/basalt/bin/basalt", help="Path to basalt binary")
    eb.add_argument("--gpu", default="0")
    eb.add_argument("--max-context", type=int, default=4096)
    eb.add_argument("--score-top", type=int, default=256, help="Top-K per row (1..256 text; 0 = exact full-vocab binary)")
    eb.add_argument("--vocab-size", type=int, default=248077, help="Vocab size required when --score-top 0 (Qwen4 = 248077)")
    eb.add_argument("--ppl-t", type=int, default=16, help="Basalt scorer thread count")
    eb.add_argument("--extra-basalt-args", default="", help="Extra CLI args passed to basalt --serve (e.g. '--kv fp8')")
    eb.add_argument("--role", choices=("all", "assistant"), default="assistant")
    eb.add_argument("--limit", type=int, default=None)
    eb.add_argument("-o", "--output", default=None)
    eb.add_argument("--markdown-output", default=None)
    eb.set_defaults(func=cmd_eval_basalt)

    # eval-llama
    el = sub.add_parser("eval-llama", help="Evaluate llama.cpp GGUF with exact full-vocab FP32/FP64 log-softmax")
    el.add_argument("--ref", required=True, help="Saved BF16 reference .safetensors/.npz")
    el.add_argument("--gguf", required=True, help="Path to GGUF file (first shard if split)")
    el.add_argument("--tag", required=True, help="Config label (e.g. llamacpp-ud-q8-k-xl)")
    el.add_argument("--llama-dir", default="/content/qwen4-deploy/llama.cpp", help="llama.cpp source+build dir for auto-compiling llama_kl_project")
    el.add_argument("--llama-project-bin", default=None, help="Pre-compiled llama_kl_project binary path")
    el.add_argument("--ngl", type=int, default=99, help="GPU offload layers")
    el.add_argument("--ubatch", type=int, default=512, help="Micro-batch size for logit extraction")
    el.add_argument("--role", choices=("all", "assistant"), default="all")
    el.add_argument("--limit", type=int, default=None)
    el.add_argument("-o", "--output", default=None)
    el.add_argument("--markdown-output", default=None)
    el.set_defaults(func=cmd_eval_llama)

    # compare
    cp = sub.add_parser("compare", help="Compare 2 or more saved KL evaluation JSON files side by side")
    cp.add_argument("files", nargs="+", metavar="EVAL_JSON")
    cp.add_argument("--sort-by-kl", action="store_true", help="Sort rows ascending by Total KL")
    cp.add_argument("--markdown-output", default=None)
    cp.set_defaults(func=cmd_compare)

    # self-test
    st = sub.add_parser("self-test", help="Run built-in analytic KL + mock HTTP end-to-end self-test")
    st.set_defaults(func=cmd_self_test)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

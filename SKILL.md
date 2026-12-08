---
name: colab-qwen
description: >-
  在 Google Colab G4 (NVIDIA RTX PRO 6000 Blackwell, sm_120, 96 GiB VRAM) 上管理 Colab CLI 认证与 G4 实例申请、SSH 复用与多层保活、20 小时容器回收快速重建、原生 1M (1,048,576) 上下文 Qwen4-35B-A3B 部署（Basalt NVFP4 主方案与 vLLM 官方 FP8 备选方案）及公网 HTTPS 发布，并执行 Agent 负载评测 (bench_agent.py) 与 UltraData-SFT 中英文 KL 散度量化评测 (kl_eval.py)。用于需要在 Colab G4 上申请实例、运维保活、部署发布或评测 Qwen4-35B-A3B 的任务。
---

# Colab G4 `Qwen4-35B-A3B` 1M 上下文部署与评测指南

本技能覆盖 Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell Server Edition`，`sm_120`，`97,887 MiB` ≈ `95.6 GiB` VRAM，Driver `580.82.07`，CUDA `13.0`，48 vCPU，`176 GiB` RAM，`/` overlay `236 GiB`，`/dev/shm` `87 GiB`）上 `Qwen4-35B-A3B` 的全链路运维、1M 原生上下文推理部署、公网 HTTPS 发布、Agent 日常负载基准测试与中英文量化 KL 散度评测。

## 技能目录与内置文件

- [`scripts/start_best_basalt_1m.sh`](./scripts/start_best_basalt_1m.sh)：主推荐 1M 服务启动模板（`basalt` `main >= 889c97f7b` + NVFP4 + DFlash2 + `int8` KV）。
- [`scripts/start_fallback_vllm_fp8_1m.sh`](./scripts/start_fallback_vllm_fp8_1m.sh)：官方 FP8 备选模板（`vLLM 0.35.0rc1+` + MTP `k=3` + CPU Engram）。
- [`scripts/start_publish_tunnel.sh`](./scripts/start_publish_tunnel.sh)：Cloudflare Quick Tunnel 公网 HTTPS 发布脚本。
- [`scripts/bench_agent.py`](./scripts/bench_agent.py)：零依赖 Agent 负载与质量门禁评测脚本（质量门禁、前缀缓存、7 轮轨迹、C=1..8 突发与跨槽隔离）。
- [`scripts/kl_eval.py`](./scripts/kl_eval.py)：量化 KL 散度评测工具（vLLM / SGLang / Basalt / llama.cpp）。
- [`scripts/llama_kl_project.cpp`](./scripts/llama_kl_project.cpp)：`kl_eval.py eval-llama` 自动编译链接 `libllama.so` 的 GGUF 全词表精确投影器。
- [`assets/ultradata_sft_zh_en.jsonl`](./assets/ultradata_sft_zh_en.jsonl)：`openbmb/UltraData-SFT-2605` 80 条中英文预分词评测集（`25,988` 助手 tokens）。
- [`reports/qwen4_35b_a3b_g4_comparison.html`](./reports/qwen4_35b_a3b_g4_comparison.html)：28 组 Colab G4 受控推理与量化配置的交互式横向对比报告（零外部 CDN 依赖）。
- [`reports/kl_results/kl_compare.md`](./reports/kl_results/kl_compare.md)：UltraData-SFT 中英文 KL 散度汇总对比表（同目录附 `kl_Q0`–`kl_Q6` 原始 JSON 结果）。

---

## 1. Colab CLI 安装、认证与 G4 实例申请

### 1.1 安装 `google-colab-cli` 与认证配置

通过 `uv` 安装官方 CLI（仓库 `https://github.com/googlecolab/google-colab-cli`，基准版本 `>= 0.8.0`）：

```bash
uv tool install google-colab-cli
# 如需从 GitHub 主干安装最新特性：
# uv tool install git+https://github.com/googlecolab/google-colab-cli.git
```

核心运行模型：

- 每个 Colab 会话对应一台计费虚拟机及其内建 Jupyter Kernel；`colab new` 分配实例，`colab stop` 释放实例并销毁容器临时磁盘 `/content`。
- 容器默认工作目录为 `/content`，文件操作统一使用绝对路径。
- 全局参数 `--auth=<oauth2|adc>` 与 `--config <path>` **必须置于子命令之前**。

两种认证模式：

- **`--auth=oauth2`（默认）**：首次调用触发浏览器 OAuth2 授权（`colab login` 或任意命令），刷新令牌保存在操作系统 Keyring（service `google-colab-cli`，account `oauth_token`），OAuth 客户端配置默认读取 `~/.colab-cli-oauth-config.json`。本地交互授权后可长期复用。
- **`--auth=adc`（无头/CI 环境）**：需通过 `gcloud` 显式申请全部四个 scope（缺少 `userinfo.email` 会返回 401，缺少 `colaboratory` 无法调用 Colab API，`gcloud` 自身要求 `cloud-platform`）：

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

常用认证与状态核验命令：

```bash
colab --auth=oauth2 whoami                 # 核验邮箱、scope 与过期时间（401/403 优先检查）
colab --auth=oauth2 sessions               # 查询服务端全部活动实例（无本地记录的显示为 [?]）
colab --auth=oauth2 usage                  # 查看算力单元（CU）余额与消耗速率
colab --auth=oauth2 status -s <session>    # 查看硬件规格与 Kernel 状态
colab --auth=oauth2 url -s <session>       # 输出浏览器附着链接
```

> **注意**：`colab auth -s <session>` 仅用于向远端内核注入 GCP 凭据且需要交互式 TTY，与本地 CLI 自身的 401/403 无关；无 TTY 的自动化代理不得调用 `colab auth`、`colab repl`、`colab drivemount` 或不带 `-- <cmd>` 的裸 `colab ssh`。

### 1.2 核验配额并申请 G4 实例

优先使用 **`agy-colab-panel-sniper` MCP**（自带排队抢占与 4 分钟独立保活），也可使用 `colab` CLI 直接申请：

- **方式 A：通过 `agy-colab-panel-sniper` MCP**
  1. 调用 `colab_panel_overview` 核对 CU 余额、现有活跃实例与保活状态；调用 `colab_panel_specs` 确认账号具备 `G4` 规格权限。
  2. 若尚未持有 G4，调用 `colab_sniper_start` 排队申请 `accelerator: "G4"`（配合 `colab_sniper_status` 查询进度、`colab_sniper_stop` 取消排队、`colab_runtime_delete` 释放实例）。
- **方式 B：通过 `google-colab-cli`**

```bash
colab --auth=oauth2 new -s g4 --gpu G4
```

- 必须显式指定 `-s <name>`；合法 `--gpu` 取值为 `T4`、`L4`、`G4`、`H100`、`A100`（传入未识别名称会静默回退至 `A100`）。
- 若 `colab new` 遇到 `503` 或超时退出，服务端可能已分配但本地未落盘 `sessions.json`，导致产生 `[?]` 孤立计费实例。先用 `colab --auth=oauth2 sessions` 确认 `endpoint` 归属，再用 CLI 自带 Python 环境精确释放：

```bash
~/.local/share/uv/tools/google-colab-cli/bin/python - <<'PY'
import os
from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import Client, Prod

endpoint = "<confirmed-orphan-endpoint>"
auth_sess = get_credentials(
    os.path.expanduser("~/.colab-cli-oauth-config.json"),
    provider=AuthProvider.OAUTH2,
)
Client(Prod(), auth_sess).unassign(endpoint)
print("unassigned:", endpoint)
PY
```

### 1.3 SSH 连接配置、端口转发与单通道复用

所有常规命令执行、代码/数据同步、后台服务管理与本地端口映射均应优先使用 SSH，而非 `colab exec`（长任务易断连）或 `colab upload`/`download`（大文件慢）。

#### 模式 A：单 G4 长期复用（配合 `agy-colab-panel` + `colab-ssh-proxy.py`，推荐）

当实例由 `agy-colab-panel` 管理时，本地 `~/.ssh/colab-ssh-proxy.py` 作为 SSH `ProxyCommand`，读取本地侧车文件 `~/.gemini/antigravity/sidecar_data/agy-colab-panel/colab/data/bridge.json`，调用本地桥接接口 `POST /api/ai/overview` 获取并按需刷新目标 `G4` 实例的 `runtimeProxyInfo`（`url` 与 `token`），再以请求头 `X-Colab-Runtime-Proxy-Token` 与 `X-Colab-Ssh-Pubkey` 桥接标准输入输出至 `wss://<proxy-host>/colab/ssh`。整个过程不向项目仓库写入任何私有 OAuth 令牌。

在本地 `~/.ssh/config` 中配置独立主机块 `Host g4`（替换 `<python_path>` 为已安装 `websockets` 的本地 Python 路径，例如 conda `dev` 环境）：

```sshconfig
Host g4
    User root
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    ConnectTimeout 45
    ControlMaster auto
    ControlPath ~/.ssh/cm-g4
    ControlPersist 4h
    ServerAliveInterval 20
    ServerAliveCountMax 3
    LocalForward 127.0.0.1:8710 127.0.0.1:8710
    ProxyCommand <python_path> ~/.ssh/colab-ssh-proxy.py --accelerator G4
```

建立唯一复用主连接并在所有后续操作中共享该连接，从而彻底规避 Colab 单实例并发 SSH 隧道上限（`HTTP 429 Already-active SSH session`）：

```bash
# 建立后台持久化 ControlMaster 与 8710 端口转发
ssh -fNM g4

# 验证连接复用状态与 GPU 硬件
ssh -O check g4
ssh g4 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && df -h / /dev/shm'

# 基于单复用连接的高速 tar 同步（推送本技能脚本与评测集至 G4）
tar -cf - -C .agents/skills/colab-qwen/scripts \
  start_best_basalt_1m.sh start_fallback_vllm_fp8_1m.sh start_publish_tunnel.sh bench_agent.py \
  | ssh g4 'mkdir -p /content/qwen4-deploy/{models,bin,logs,results,kl_eval} && tar -xf - -C /content/qwen4-deploy && chmod +x /content/qwen4-deploy/*.sh /content/qwen4-deploy/bench_agent.py'
tar -cf - -C .agents/skills/colab-qwen/scripts kl_eval.py llama_kl_project.cpp \
  | ssh g4 'tar -xf - -C /content/qwen4-deploy/kl_eval && chmod +x /content/qwen4-deploy/kl_eval/kl_eval.py'
tar -cf - -C .agents/skills/colab-qwen/assets ultradata_sft_zh_en.jsonl \
  | ssh g4 'tar -xf - -C /content/qwen4-deploy/kl_eval'
```

#### 模式 B：纯 `google-colab-cli` 与多会话并行隔离

`colab ssh` 内部对所有实例均使用固定主机名 `root@colab-runtime`。若同时操作多个 Colab 会话且本地开启了全局 `ControlMaster auto`，复用同一控制套接字会导致命令串机。多会话并行时必须禁用 `ControlMaster` 并使用独立虚拟主机名：

```bash
ssh -o ControlMaster=no -o ControlPath=none \
  -o ProxyCommand="colab --auth=oauth2 ssh --proxy-mode -s <session>" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
  -T root@<session>-isolated '<cmd>' </dev/null
```

使用纯 CLI 代理时，合并巡检命令并在启动后台任务后立即断开连接；多进程并发操作不同临时会话时，为每个进程传入独立的 `--config /tmp/colab-<role>.json` 避免写锁 `sessions.json` 冲突。

#### HTTP 429 `already-active-session` 恢复

若因客户端异常中断导致服务端 `sshd` 残留孤立隧道而返回 `HTTP 429`：

1. 先在本地终止残留主连接与代理进程：`ssh -O exit g4 2>/dev/null || true; rm -f ~/.ssh/cm-g4`。
2. 使用 `colab` CLI 强制清理并重连：

```bash
colab --auth=oauth2 ssh --force -s <session> -- 'true'
```

3. 若实例由面板管理（无 CLI 会话名），通过 Jupyter Kernel（例如面板或 Colab MCP `execute_code`）在容器内执行与 `colab ssh --force` 等价的清理命令，杀掉 `sshd` 主进程下的残留子会话（不终止主守护进程），再重新 `ssh -fNM g4`：

```bash
pkill -P $(pgrep -o -x sshd)
```

---

## 2. 实例保活与 20 小时容器回收恢复

### 2.1 空闲回收的三层独立机制

实测表明，即便后台进程使 GPU 利用率接近 100%，仅维持 SSH 连接仍会在约 90～180 分钟后触发 Colab 空闲回收。原因在于 Colab 存在三层独立状态：

1. **隧道前端（TFE）空闲计时**：`GET https://colab.research.google.com/tun/m/<endpoint>/keep-alive/?authuser=0`（需携带 `X-Colab-Tunnel: Google` 与 OAuth2 Bearer）刷新隧道 `LastActiveTime`。
2. **Runtime Proxy Token 续期**：`GET /tun/m/assignments` 下发的 `runtimeProxyInfo.token` 有效期 3600 秒；仅刷新 token 不会重置空闲回收计时器。
3. **容器内 Jupyter Kernel `last_activity`**：仅在通过内核 WebSocket（`/api/kernels/<kernel_id>/channels`）实际执行代码时推进。

SSH（`wss://.../colab/ssh`）同时绕过 TFE `/keep-alive/` 与 Jupyter Kernel 两层，因此必须配置独立的非 SSH 保活。

### 2.2 保活方案配置

1. **首选：`agy-colab-panel` 4 分钟独立后台保活**
   - 调用 MCP 工具 `colab_runtime_keepalive` 开启常驻保活（或立即执行一次续期）。后台调度器每 4 分钟（`240s`）对所有活跃实例同步刷新代理状态与 Jupyter Kernel WebSocket 心跳，不占用 `/colab/ssh` 隧道名额。
   - 核验日志位于 `~/.gemini/antigravity/sidecar_data/agy-colab-panel/colab/logs/sidecar.log`，也可通过 `colab_panel_overview` 确认 `keepAliveEnabled: true` 与 `last_error: ""`。
2. **备选：纯 CLI 三层无干扰保活（无面板时每 10 分钟定时执行）**
   - 直接复用 `google-colab-cli` 自带 Python 环境，依次完成（a）到期前 15 分钟内加排他锁刷新 `sessions.json` 中 token、（b）请求 TFE `/keep-alive/`、（c）对 `idle` 内核发送静默 `execute("pass", silent=True, store_history=False)` 并立即 `stop(shutdown_kernel=False)`：

```bash
~/.local/share/uv/tools/google-colab-cli/bin/python - <<'PY'
import os, time, requests
from datetime import datetime, timedelta, timezone
from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import ACCEPT_JSON_HEADER, COLAB_CLIENT_AGENT_HEADER, Client, Prod, TUN_ENDPOINT
from colab_cli.runtime import ColabRuntime
from colab_cli.state import StateStore

targets = ("g4",)
store = StateStore()
auth_sess = get_credentials(os.path.expanduser("~/.colab-cli-oauth-config.json"), provider=AuthProvider.OAUTH2)
by_ep = {a.endpoint: a for a in Client(Prod(), auth_sess).list_assignments()}
now = datetime.now(timezone.utc)
snap = {}
with store._lock_exclusive() as f:
    sessions = store._load_raw(f)
    changed = False
    for name in targets:
        s = sessions.get(name)
        remote = by_ep.get(s.endpoint) if s else None
        if s and remote:
            if not s.token_expires_at or (s.token_expires_at - now) <= timedelta(minutes=15):
                info = remote.runtime_proxy_info
                s.token, s.url, s.token_expires_at = info.token, info.url, info.expires_at()
                sessions[name] = s
                changed = True
            snap[name] = s
    if changed:
        store._save_raw(f, sessions)

for name, s in snap.items():
    tfe_stat = "err"
    try:
        r = auth_sess.get(
            f"{Prod().domain}{TUN_ENDPOINT}/{s.endpoint}/keep-alive/",
            params={"authuser": "0"},
            headers={"X-Colab-Tunnel": "Google", ACCEPT_JSON_HEADER["key"]: ACCEPT_JSON_HEADER["value"], COLAB_CLIENT_AGENT_HEADER["key"]: COLAB_CLIENT_AGENT_HEADER["value"]},
            timeout=15,
        )
        tfe_stat = str(r.status_code)
    except Exception as exc:
        tfe_stat = f"err:{type(exc).__name__}"
    k_stat = "err"
    try:
        k = requests.get(f"{s.url.rstrip('/')}/api/kernels/{s.kernel_id}", headers={"X-Colab-Runtime-Proxy-Token": s.token, "X-Colab-Client-Agent": "colab-cli"}, timeout=15).json() if s.kernel_id else {}
        if k.get("execution_state") == "busy":
            k_stat = "busy_skip"
        else:
            rt = ColabRuntime(s.url, s.token, kernel_id=s.kernel_id, session_id=s.session_id)
            try:
                ws = rt.kernel_client._manager.client
                mid = ws.execute("pass", silent=True, store_history=False, allow_stdin=False)
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    try:
                        m = ws.get_shell_msg(timeout=1.0)
                        if m.get("parent_header", {}).get("msg_id") == mid:
                            k_stat = m.get("content", {}).get("status", "unknown")
                            break
                    except Exception:
                        continue
            finally:
                rt.stop(shutdown_kernel=False)
    except Exception as exc:
        k_stat = f"err:{type(exc).__name__}"
    print(name, f"tfe={tfe_stat}", f"kernel={k_stat}")
PY
```

   - 正常输出应为 `g4 tfe=200 kernel=ok`（或 `busy_skip`）。单会话应急也可执行 `echo "1" | colab --auth=oauth2 exec -s g4 --timeout 15`，但该方式不刷新 TFE `/keep-alive/` 且多次写锁 `sessions.json`。
3. **SSH 与容器进程持久化**
   - `~/.ssh/config` 保持 `ServerAliveInterval 20`、`ServerAliveCountMax 3`、`ControlPersist 4h`。
   - 远端所有推理服务、隧道进程和长耗时评测统一放在 `tmux` 会话中（`qwen4-server`、`qwen4-tunnel`），避免本地 SSH 抖动导致服务退出。

### 2.3 约 20 小时容器强制回收与 5 分钟快速重建

保活仅防止空闲回收，无法突破 Colab 单次运行时约 12～24 小时（实测约 20 小时）的容器强制回收。发生回收时，宿主机与容器 hostname 会变更并分配全新空容器。

| 存储位置 | 容器回收后状态 | 建议策略 |
| :--- | :--- | :--- |
| `/` overlay（`/content/*`、`/opt/envs/*`、`/root/.cache/*`、`apt` 包）与 `/dev/shm/*` | **全部清空** | 仅存可重新下载/编译的权重、环境与运行日志 |
| 本地工作区（本技能 `.agents/skills/colab-qwen/`、拉回的评测报告、本地备份的 `ref_bf16_top256.safetensors`） | **完好保留** | 作为唯一真源，回收后直接向容器同步 |
| Google Drive（`/content/drive/MyDrive`，需先人工授权挂载） | **持久保留** | 写入大产物时采用 `.tmp` -> `mv` -> `sync` 原子落盘 |

**5 分钟快速重建清单（主推 Basalt 1M 方案）**：

1. **重建 SSH 主连接**：确认 G4 实例在线后执行 `rm -f ~/.ssh/cm-g4 && ssh -fNM g4 && ssh g4 'nvidia-smi -L && df -h / /dev/shm'`。
2. **安装编译工具并创建目录（约 15 秒）**：
   ```bash
   ssh g4 'apt-get update -qq && apt-get install -y -qq aria2 ninja-build && mkdir -p /content/qwen4-deploy/{models,bin,logs,results,kl_eval}'
   ```
3. **同步本技能脚本与评测集**：按第 1.3 节 `tar | ssh g4` 命令同步至 `/content/qwen4-deploy/` 与 `/content/qwen4-deploy/kl_eval/`。
4. **编译 `basalt main`（约 71 秒）+ 下载 32 GiB `.basalt` 权重（`hf-xet` ~215 MB/s，约 2.5 分钟）+ 下载静态 `cloudflared`（约 3 秒）**：按第 3.1 节与第 3.3 节命令执行。
5. **生成 `.api_key` 并在 `tmux` 启动服务与隧道**：启动 `qwen4-server`（冷加载约 8.2 秒）和 `qwen4-tunnel`，按第 3.3 节完成 `401/200` 与对话验证。

---

## 3. 最优 1M 上下文 `Qwen4-35B-A3B` 部署与对外 Publish

`Qwen4-35B-A3B` 总参数 `56.8B`（`35B` MoE + `20.5B` Engram PLE + `2B` MTP），在官方 `config.json` 中声明 `max_position_embeddings: 1048576`（`rope_type: "default"`、`rope_theta: 10000000`、`partial_rotary_factor: 0.25`），**原生支持 `1,048,576`（1M）上下文，无需 YaRN、`rope_scaling` 或 `--hf-overrides`**。

### 3.1 主推荐方案：`jesdga95/basalt` `main` (`>= 889c97f7b`) + `jesdga/Qwen4-35B-A3B-Basalt`

在 Colab G4（`sm_120`，`95.6 GiB` VRAM）实测中，该方案为综合速度、1M 容量与量化保真度的最优选择：

- **显存与 1M 容量**：权重文件 `32.03 GiB`（W4A16 NVFP4 + `IQ4_NL` RAM PLE + DFlash2 投机草稿头），服务加载 `8.2s`，空闲显存占用 `22.8 GiB`（剩余 `74.4 GiB`），弹性 `int8` KV 上限 `7,924,480` tokens（**`7.56× @ 1M`**）。
- **Agent 吞吐与长上下文实测**（连续 3 轮完整 `--scenarios all` 零死锁/零重启/零泄漏）：7 轮编程 Agent 轨迹 `504–636.5 tok/s`（Run1 `504.1` / Run2 `559.0` / 独立验收 Run3 `636.5`），65K 热前缀解码 `383–431 tok/s`，Burst `C=8` 聚合 `625–670 tok/s`（单请求 p50 `148–155 tok/s`），`218,196`-token 长上下文大海捞针探针实测 `TTFT 7.00s`、解码 `901.2 tok/s` 且精确命中。
- **量化保真度**：UltraData-SFT 中英文 KL 散度 `0.03426 ± 0.00226`（ZH `0.03999` / EN `0.02855`，Top-1 `95.47%`，Top-5 `99.88%`，`ΔPPL +0.004`），比 vLLM W4A4 NVFP4（`0.0550–0.0568`）低 `1.65×`，中文无断崖（ZH/EN 比值 `1.40×` 低于官方 FP8 的 `1.54×`）。如需未量化 KV，可通过 `KV_DTYPE=fp16` 切换（KL `0.03341`，`~3.3× @ 1M`）。

#### 为何必须编译 `main >= 889c97f7b` 而非预编译 `v0.7.1`

- 预编译 `v0.7.1` 在 `--max-context 1048576` 下经历多轮会话缓存满载与弹性 KV 收缩后，在 `C=8` 并发突发遇到 3-token 尾部提示进入 `verify window` 时会触发 CPU-GPU doorbell 死锁（日志报 `host at layer step 1; the GPU rang 0`，60 秒后看门狗退出码 `70`）。
- `main`（`889c97f7b`，领先 `v0.7.1` 204 个提交）包含多项关键修复：`1cb7efe56`（`verify window` 提前返回时重置 `job_of`）、`69851789b`（流水线驱动在所有退出路径停止 warm batch）、`05d1b7474`（按次声明 PLE pool）、`4b9700c3a`（KV 映射后稳定 `cache_regrow`）、`f7e8e3040`（DFlash2 lane 0 尺寸）、`416337056`（全 `--max-context` 范围 decode top-k cluster kernel）及 `eb80f6acc`/`7ce91abeb`（准确的弹性 KV 上限）。

#### 编译、环境准备与权重下载（在 `g4` 容器内执行）

```bash
# 1. 拉取并源码编译 basalt main（仅编 qwen4exp 与 sm_120，约 71 秒）
git clone https://github.com/jesdga95/basalt /content/qwen4-deploy/basalt-src
cd /content/qwen4-deploy/basalt-src
git log -1 --oneline    # 确认 commit >= 889c97f7b
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build     # 输出 /content/qwen4-deploy/basalt-src/bin/basalt

# 2. 创建轻量 Python 3.12 环境供 basalt serve 与 hf 下载使用（如已装 /opt/envs/vllm-qwen4 也可复用）
uv venv /opt/envs/basalt --python 3.12
uv pip install --python /opt/envs/basalt/bin/python \
  -r /content/qwen4-deploy/basalt-src/requirements.txt "huggingface_hub[hf_xet]"

# 3. 下载单文件 NVFP4 + DFlash2 权重包（32.03 GiB，HF 直连约 215 MB/s）
/opt/envs/basalt/bin/hf download jesdga/Qwen4-35B-A3B-Basalt \
  Qwen4-35B-A3B-NVFP4.basalt \
  --local-dir /content/qwen4-deploy/models
```

#### 关键启动参数说明与运行

- **`--answer-room 0`**：必须显式关闭。默认 `auto` 在 `max_tokens=1024` 时会将思考阶段截断在约 `496` tokens，导致推理不完整。
- **`--more-samplers on`**：启用 `top_k: 20` 等完整采样参数（不开启时 Qwen4 推荐的 `top_k` 不生效）。
- **`--max-running 16`**：针对 `C=1..8` 并发突发合理分配 16 槽位（弹性 KV `7.92M` tokens，避免无谓元数据开销）。
- **`--ple-io ram`**：Basalt 仅支持 `direct|ram` 两种 PLE 模式，`ram` 将 10.7 GiB `IQ4_NL` PLE 表常驻主机内存。
- **`--allowed-host ".trycloudflare.com"` 与 `--image-remote-only`**：配合 `--api-key-file` 放行 Cloudflare Tunnel Host 头并禁止读取服务端本地图片路径。

使用本技能内置脚本 [`scripts/start_best_basalt_1m.sh`](./scripts/start_best_basalt_1m.sh) 在 `tmux` 中启动（支持通过环境变量覆盖 `PORT`、`KV_DTYPE`、`MAX_RUNNING`、`ALLOWED_HOST`、`PYTHON_BIN` 等）：

```bash
# 确保已生成 /content/qwen4-deploy/.api_key（见第 3.3 节）
tmux new-session -d -s qwen4-server '/content/qwen4-deploy/start_best_basalt_1m.sh'

# 检查启动日志（应看到 ctx=1048576, drafter=dflash2, elastic slots=16 ceiling=7924480）
tail -n 40 /content/qwen4-deploy/logs/prod_server.log
```

### 3.2 高精度官方 FP8 备选方案：`vLLM 0.35.0rc1+` + `Qwen/Qwen4-35B-A3B-FP8`

当任务要求官方 FP8 权重、更低量化 KL（`0.02226`，Top-1 `96.56%`，`FP8 KV` 较 `BF16 KV` 仅增加 `+0.00007` KL）或任意非轮次边界共享前缀的块级自动前缀缓存（Block APC，65K 热 TTFT `71–90 ms`）时，切换到此备选方案：

- **实测指标**：`--max-model-len 1048576`、`3,877,869` KV tokens（`3.70× @ 1M`）、7 轮轨迹 `301.3 tok/s`、Burst `C=8` `578.5 agg tok/s`（p95 TTFT `3.04s`）。

#### 环境安装、权重下载与启动（在 `g4` 容器内执行）

```bash
# 1. 创建独立 vLLM 虚拟环境（需 vllm >= 0.35.0rc1 nightly 才包含 Qwen4MoeForConditionalGeneration 与 qwen4 解析器）
uv venv /opt/envs/vllm-qwen4 --python 3.12
uv pip install --python /opt/envs/vllm-qwen4/bin/python \
  --pre vllm --extra-index-url https://wheels.vllm.ai/nightly/cu130
uv pip install --python /opt/envs/vllm-qwen4/bin/python ninja "huggingface_hub[hf_xet]" safetensors

# 2. 验证 Qwen4 模型与解析器注册
/opt/envs/vllm-qwen4/bin/python -c \
  "import vllm; from vllm.model_executor.models import ModelRegistry; \
   assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs(); print('vllm:', vllm.__version__)"

# 3. 下载官方 FP8 权重（约 57 GiB）
/opt/envs/vllm-qwen4/bin/hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /content/qwen4-deploy/models/Qwen4-35B-A3B-FP8
```

使用 [`scripts/start_fallback_vllm_fp8_1m.sh`](./scripts/start_fallback_vllm_fp8_1m.sh) 启动（启动前先停止 `qwen4-server` 释放显存）：

```bash
tmux kill-session -t qwen4-server 2>/dev/null || true
tmux new-session -d -s qwen4-server '/content/qwen4-deploy/start_fallback_vllm_fp8_1m.sh'
```

**vLLM 已知注意项**：

- 启动环境必须将 `/opt/envs/vllm-qwen4/bin` 置于 `PATH` 前端并设置 `CUDA_HOME=/usr/local/cuda`（脚本已内置），否则缺失 `ninja` 会导致 FlashInfer 内核回退。
- **批量预填充漂移（`c=4` caveat）**：`vLLM 0.35.0rc1` 在 Qwen4 GDN/PLE 路径上，单请求预填充（`concurrency=1`）完全确定且比特精确，但多序列打包预填充（`concurrency=4`）存在约 `0.0039` assistant / `0.139` full-seq 的 KL 漂移。日常生成影响有限，但执行第 5 节 KL 评测时必须强制 `--max-num-seqs 1` 与 `--concurrency 1`。

### 3.3 对外发布（Publish）与端到端验证

Colab 原生代理域名（`https://8080-<endpoint>...colab.dev`）需要每小时轮换的 `X-Colab-Runtime-Proxy-Token`，且对 `8710` 等非 8080 端口与 `/proxy/8710` 路径均返回 `404`，不适合作为标准模型 API 入口。对外发布提供两条标准通道：

#### 1. 生成高熵 API 密钥（`chmod 600`）

```bash
ssh g4 'umask 077 && printf "qwen4-key-%s\n" "$(openssl rand -hex 16)" > /content/qwen4-deploy/.api_key && chmod 600 /content/qwen4-deploy/.api_key'
```

Basalt 原生 `--api-key-file`（常量时间 `hmac.compare_digest` 比对，零代理开销）同时保护 OpenAI `/v1/*`（`Authorization: Bearer <API_KEY>`）、Anthropic `/v1/messages`（`x-api-key: <API_KEY>`）、`/v1/responses` 以及 `/metrics`、`/slots`、`/props`。vLLM 备选脚本通过 `--api-key` 保护 `/v1/*`。切勿将真实密钥写入 Git 仓库或共享文档。

#### 2. 通道一：本地 Mac 隧道访问

在 `ssh -fNM g4` 保持活跃期间，`LocalForward 127.0.0.1:8710 127.0.0.1:8710` 直接将远端服务映射到本机：

- OpenAI Base URL：`http://127.0.0.1:8710/v1`
- Anthropic Base URL（Basalt 原生）：`http://127.0.0.1:8710`（端点 `/v1/messages`）

#### 3. 通道二：公网 HTTPS 发布（Cloudflare Quick Tunnel）

在 `g4` 下载静态 `cloudflared` 并使用 [`scripts/start_publish_tunnel.sh`](./scripts/start_publish_tunnel.sh) 拉起公网隧道：

```bash
ssh g4 'curl -fsSL -o /content/qwen4-deploy/bin/cloudflared \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && \
  chmod +x /content/qwen4-deploy/bin/cloudflared'

ssh g4 'tmux new-session -d -s qwen4-tunnel "/content/qwen4-deploy/start_publish_tunnel.sh"'

# 提取分配的公网 HTTPS 地址（<PUBLIC_URL>）
ssh g4 'grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" /content/qwen4-deploy/logs/cloudflared.log | tail -n 1'
```

> 如需固定不变的公网域名，可将 `cloudflared` 替换为带凭证的 Cloudflare Named Tunnel、自有 VPS `ssh -R` 反向隧道或 Tailscale。使用自定义域名时，同步修改 `start_best_basalt_1m.sh` 的 `ALLOWED_HOST` 环境变量。

#### 4. 端到端安全与协议验证（使用占位符 `<API_KEY>`、`<PUBLIC_URL>`）

```bash
export API_KEY="<API_KEY>"
export PUBLIC_URL="<PUBLIC_URL>"   # 例如 https://<your-tunnel>.trycloudflare.com（本地测隧道则改为 http://127.0.0.1:8710）

# 1) 鉴权门禁校验：无密钥与错误密钥均须返回 401；正确密钥返回 200 且 n_ctx=1048576
curl -s -o /dev/null -w "unauth=%{http_code}\n" "${PUBLIC_URL}/v1/models"
curl -s -o /dev/null -w "wrong_key=%{http_code}\n" -H "Authorization: Bearer invalid" "${PUBLIC_URL}/v1/models"
curl -fsS -H "Authorization: Bearer ${API_KEY}" "${PUBLIC_URL}/v1/models" | python3 -m json.tool

# 2) OpenAI /v1/chat/completions（思维链分离与 Qwen4 采样）
curl -fsS "${PUBLIC_URL}/v1/chat/completions" \
  -H "Authorization: Bearer ${API_KEY}" -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply with OK only."}],"temperature":1.0,"top_p":0.95,"top_k":20,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}'

# 3) Anthropic /v1/messages（Basalt 原生 x-api-key 与 thinking 块）
curl -fsS "${PUBLIC_URL}/v1/messages" \
  -H "x-api-key: ${API_KEY}" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","max_tokens":128,"messages":[{"role":"user","content":"Reply with VERIFIED only."}]}'
```

Python `openai` SDK 示例：

```python
from openai import OpenAI

client = OpenAI(base_url="<PUBLIC_URL>/v1", api_key="<API_KEY>")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "解释 Qwen4 的 Engram PLE 作用"}],
    temperature=1.0, top_p=0.95, max_tokens=1024,
    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}},
)
print(getattr(resp.choices[0].message, "reasoning_content", None), resp.choices[0].message.content)
```

---

## 4. 日常 Agent 负载性能与质量门禁评测

使用内置的零依赖脚本 [`scripts/bench_agent.py`](./scripts/bench_agent.py)（Python 3.9+ 标准库）对推理服务进行标准化 Agent 负载基准测试。

### 4.1 Qwen4 采样与思维链约束

- **标准采样参数**：`--temperature 1.0 --top-p 0.95 --extra-body '{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}'`。
- **严禁使用 `reasoning_effort: "medium"`**：Qwen4 仅支持 `off`/`none`、`low`、`high`、`xhigh`；`bench_agent.py` 已内置拦截校验，传入 `"medium"` 会直接报错退出。
- **多轮思维链保留**：`--history-reasoning auto`（默认）在检测到 `preserve_thinking: true` 时，自动在多轮 `trajectory` 与 `burst` 历史中保留结构化 `reasoning_content`（或内联 `<think>...</think>`）。

### 4.2 评测场景说明

| 场景 (`--scenarios`) | 评测内容与核心指标 |
| :--- | :--- |
| `quality` | 5 项确定性功能门禁：`single_tool_call`、`parallel_tool_calls`、`reasoning_separation_hygiene`、`strict_json_arg_types`、`long_context_bug_needle`（32K～37K 合成仓库约 55%～60% 深度定位计费缺陷并验证单测）。注：Qwen4-35B-A3B 在 37K 下常先调 `read_file` 复核目标行再编辑，单轮严格断言常见 `4/5`，在 `--quick`（8K）或两轮交互下可稳定通过 `5/5`。 |
| `prefix` | `4K, 16K, 32K, 65K` 上下文冷/热前缀缓存 TTFT 与解码 TPS。 |
| `trajectory` | 7 轮串联编程 Agent 轨迹（`grep_search` -> `read_file` -> 读测试 -> `run_command` 失败 -> `edit_file` -> 复测通过 -> 总结），衡量累计前缀缓存命中率、投机接受率与端到端耗时。 |
| `burst` | `C=1, 2, 4, 8` 并发屏障突发（每会话 2 轮、50% 共享仓库前缀），输出单请求/聚合 TPS、p95 TTFT 及 **跨槽隔离金丝雀检测**（每会话注入唯一 `CANARY-C<C>-S<idx>-<HEX6>`，跨全会话及历史并发层扫描串写泄漏）。 |

### 4.3 运行命令（冒烟、全量、横向对比与 >200K 长上下文探针）

```bash
export API_KEY="<API_KEY>"
BASE_URL="http://127.0.0.1:8710/v1"

# 1. 快速冒烟（2K/8K, C=1/2/4, 4 轮, 8K needle）
python3 /content/qwen4-deploy/bench_agent.py \
  --base-url "$BASE_URL" --api-key "$API_KEY" --model Qwen4-35B-A3B \
  --tag basalt-1m-quick --quick --temperature 1.0 --top-p 0.95 --seed 42 \
  --extra-body '{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}' \
  -o /content/qwen4-deploy/results/basalt_1m_quick.json --markdown-output /content/qwen4-deploy/results/basalt_1m_quick.md

# 2. 完整回归（65K prefix、7 轮 trajectory、C=1..8 burst 与跨槽隔离；改引擎/参数后建议连跑 2 轮）
python3 /content/qwen4-deploy/bench_agent.py \
  --base-url "$BASE_URL" --api-key "$API_KEY" --model Qwen4-35B-A3B \
  --tag basalt-main-1m-r1 --scenarios all --temperature 1.0 --top-p 0.95 --seed 42 \
  --extra-body '{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}' \
  -o /content/qwen4-deploy/results/basalt_main_1m_r1.json --markdown-output /content/qwen4-deploy/results/basalt_main_1m_r1.md

# 3. 多配置横向对比
python3 /content/qwen4-deploy/bench_agent.py \
  --compare /content/qwen4-deploy/results/basalt_main_1m_r1.json /content/qwen4-deploy/results/vllm_fp8_1m.json \
  --markdown-output /content/qwen4-deploy/results/compare.md
```

**>131K / 200K+ 长上下文流式大海捞针探针**（验证服务真实工作在 >131K 区间，无静默截断或显存溢出）：

```bash
python3 - <<'PY'
import json, os, time, urllib.request
base_url = os.environ.get("BASE_URL", "http://127.0.0.1:8710/v1")
filler = "2026-12-08 INFO worker shard=04 latency_ms=14 status=ok payload=routine_telemetry_record\n"
needle = '{"service":"ledger-sync","port":48917,"checksum":"cobalt-orca-7741"}\n'
body = (filler * 5200) + needle + (filler * 4300)  # ~218K tokens, ~55% depth
payload = json.dumps({
    "model": "Qwen4-35B-A3B", "stream": True, "stream_options": {"include_usage": True},
    "temperature": 0.0, "max_tokens": 256,
    "messages": [
        {"role": "system", "content": "Extract the exact JSON record for service ledger-sync."},
        {"role": "user", "content": body + "\nReturn only the JSON with port and checksum."},
    ],
}).encode()
req = urllib.request.Request(f"{base_url}/chat/completions", data=payload,
    headers={"Authorization": f"Bearer {os.environ['API_KEY']}", "Content-Type": "application/json"})
t0, ttft, out, usage = time.perf_counter(), None, [], None
with urllib.request.urlopen(req, timeout=300) as resp:
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        ev = json.loads(line[6:])
        usage = ev.get("usage") or usage
        d = (ev.get("choices") or [{}])[0].get("delta") or {}
        if (d.get("content") or d.get("reasoning_content")) and ttft is None: ttft = time.perf_counter() - t0
        if d.get("content"): out.append(d["content"])
t_total, text = time.perf_counter() - t0, "".join(out)
assert "48917" in text and "cobalt-orca-7741" in text, f"needle miss: {text}"
ptok, ctok = (usage or {}).get("prompt_tokens", 0), (usage or {}).get("completion_tokens", 0)
print(f"PASS prompt={ptok} comp={ctok} ttft={ttft:.3f}s decode={ctok/max(t_total-(ttft or t_total),1e-6):.1f} tok/s")
PY
```

---

## 5. UltraData-SFT 中英文 KL 散度量化损失评测

使用 [`scripts/kl_eval.py`](./scripts/kl_eval.py)、[`scripts/llama_kl_project.cpp`](./scripts/llama_kl_project.cpp) 与预分词语料 [`assets/ultradata_sft_zh_en.jsonl`](./assets/ultradata_sft_zh_en.jsonl)，在完全一致的官方 Qwen4 token ID 序列上量化不同推理引擎与量化格式的 $D_{\text{KL}}(P_{\text{BF16}} \parallel P_{\text{quant}})$。

### 5.1 评测语料与工具自检

- **语料构成**：来自 `openbmb/UltraData-SFT-2605`（Apache-2.0，经公开镜像 `majentik/ultradata-sft-calib` 以 `seed=42` 分层采样），使用官方 `Qwen/Qwen4-35B-A3B` BPE（词表 `248,077`）与 `encoding_qwen4.py` 精确助手掩码预分词。
- **统计规模**：80 条对话（40 中文 `12,957` 助手 tokens + 40 英文 `13,031` 助手 tokens = `25,988` 助手 tokens，`10,983` think + `15,005` no_think；总 `38,327` tokens，最大序列长度 `1,399`）。BF16 Top-256 参考分布覆盖 `99.91%` 助手概率质量。
- **工具内置自检**（零 GPU 依赖，可随时在本地或 G4 运行）：

```bash
python3 scripts/kl_eval.py self-test
```

### 5.2 步骤 1：提取比特精确的 BF16 参考分布

下载未量化 BF16 `Qwen/Qwen4-35B-A3B`（约 `106 GiB`，CPU Engram 卸载后约占 `72.7 GiB` VRAM + `41 GiB` RAM），并**强制单序列、关闭前缀缓存、使用 Triton MoE** 以保证确定性与零批处理漂移：

```bash
# 1. 下载未量化 BF16 权重
/opt/envs/vllm-qwen4/bin/hf download Qwen/Qwen4-35B-A3B \
  --local-dir /content/qwen4-deploy/tmp_bf16

# 2. 启动确定性 BF16 参考服务（--max-num-seqs 1 --no-enable-prefix-caching --moe-backend triton）
export PATH="/opt/envs/vllm-qwen4/bin:$PATH" CUDA_HOME=/usr/local/cuda
/opt/envs/vllm-qwen4/bin/vllm serve /content/qwen4-deploy/tmp_bf16 \
  --served-model-name Qwen4-35B-A3B-BF16 --dtype bfloat16 \
  --host 127.0.0.1 --port 8710 \
  --trust-remote-code --language-model-only --skip-mm-profiling \
  --max-model-len 4096 --max-num-seqs 1 --no-enable-prefix-caching \
  --moe-backend triton --gpu-memory-utilization 0.92 \
  --max-logprobs 256 --engram-config '{"cpu_offload": true}'

# 3. 提取 Top-256 BF16 参考文件（约 60 MB，兼容 basalt-quality-v2-reference 格式；建议拉回本地持久化）
/opt/envs/vllm-qwen4/bin/python /content/qwen4-deploy/kl_eval/kl_eval.py extract-ref \
  --dataset /content/qwen4-deploy/kl_eval/ultradata_sft_zh_en.jsonl \
  --backend openai --base-url http://127.0.0.1:8710/v1 \
  --k-cap 256 --concurrency 1 \
  -o /content/qwen4-deploy/kl_eval/ref_bf16_top256.safetensors

# 4. 必做自检（Q0）：同一 BF16 服务自测须满足 KL = 0.00000 ± 0.00000, Top-1 = 100.00%
/opt/envs/vllm-qwen4/bin/python /content/qwen4-deploy/kl_eval/kl_eval.py eval-openai \
  --ref /content/qwen4-deploy/kl_eval/ref_bf16_top256.safetensors \
  --base-url http://127.0.0.1:8710/v1 --k-logprobs 256 --concurrency 1 --limit 12 \
  --tag Q0-BF16-SelfCheck \
  -o /content/qwen4-deploy/kl_eval/results/kl_Q0_bf16_selfcheck.json
```

### 5.3 步骤 2：分引擎评测候选量化格式

确认已有 `ref_bf16_top256.safetensors` 后，按各引擎特性分别打分（每次评测独占 GPU 显存）：

#### 1. vLLM（官方 FP8 / NVFP4）

启动待测 vLLM 服务时务必加上 `--max-num-seqs 1 --no-enable-prefix-caching --max-logprobs 256`（避免 vLLM `c=4` 批量预填充打包漂移），并以 `--concurrency 1` 评测：

```bash
/opt/envs/vllm-qwen4/bin/python /content/qwen4-deploy/kl_eval/kl_eval.py eval-openai \
  --ref /content/qwen4-deploy/kl_eval/ref_bf16_top256.safetensors \
  --base-url http://127.0.0.1:8710/v1 --k-logprobs 256 --concurrency 1 \
  --tag Q1b-vLLM-FP8-FP8KV \
  -o /content/qwen4-deploy/kl_eval/results/kl_Q1b_vllm_fp8_fp8kv.json
```

> SGLang 可使用 `--backend sglang-native --base-url http://127.0.0.1:8710 --k-logprobs 128 --concurrency 1`。

#### 2. Basalt（`.basalt` 包）

`eval-basalt` 直接拉起原生 `basalt --serve --prompt-cache 0 --ppl-out`（评测前须先停掉占用 GPU 的线上推理服务）；支持 `--score-top 256`（文本 Top-256，与 `basalt-bench --quality` 5 位小数一致）或 `--score-top 0 --vocab-size 248077`（全词表二进制精确投影）：

```bash
/opt/envs/vllm-qwen4/bin/python /content/qwen4-deploy/kl_eval/kl_eval.py eval-basalt \
  --ref /content/qwen4-deploy/kl_eval/ref_bf16_top256.safetensors \
  --pack /content/qwen4-deploy/models/Qwen4-35B-A3B-NVFP4.basalt \
  --basalt-bin /content/qwen4-deploy/basalt-src/bin/basalt \
  --score-top 256 \
  --extra-basalt-args '--ple-io ram --kv int8' \
  --tag Q4b-Basalt-NVFP4-INT8KV \
  -o /content/qwen4-deploy/kl_eval/results/kl_Q4b_basalt_int8kv.json
```

#### 3. `llama.cpp`（GGUF 全词表精确投影）

`llama-server` 拒绝 `/v1/completions` 的 `echo: true`。因此先以共享库方式编译 `ggml-org/llama.cpp`（生成 `libllama.so`）：

```bash
git clone https://github.com/ggml-org/llama.cpp /content/qwen4-deploy/llama.cpp
cmake -S /content/qwen4-deploy/llama.cpp -B /content/qwen4-deploy/llama.cpp/build -G Ninja \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="120a" \
  -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_CURL=ON -DBUILD_SHARED_LIBS=ON
cmake --build /content/qwen4-deploy/llama.cpp/build --target llama-server llama -j 16
```

随后运行 `eval-llama`，脚本会自动编译同目录下的 `llama_kl_project.cpp` 并链接 `libllama.so` 输出全词表 FP32/FP64 精确投影 KL：

```bash
/opt/envs/vllm-qwen4/bin/python /content/qwen4-deploy/kl_eval/kl_eval.py eval-llama \
  --ref /content/qwen4-deploy/kl_eval/ref_bf16_top256.safetensors \
  --gguf /dev/shm/gguf/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --llama-dir /content/qwen4-deploy/llama.cpp \
  --tag Q3-GGUF-UD-Q6_K_XL \
  -o /content/qwen4-deploy/kl_eval/results/kl_Q3_gguf_q6.json
```

> 预编译 Hyperflare 包（`JMNI-Labs/Qwen4-35B-A3B-FLARE` `gb202-tp1`）未编译 `--prompt-logprobs`，无法直接通过 HTTP 提取输入对数概率；如需参考其权重级损失，可用 vLLM 评测其公开底层权重 `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`，但需注意 vLLM 执行 W4A4 动态激活量化而 Hyperflare 运行时执行 W4A16。

### 5.4 步骤 3：汇总对比与结果判读

生成按总 KL 升序排列的 Markdown 对比表：

```bash
/opt/envs/vllm-qwen4/bin/python /content/qwen4-deploy/kl_eval/kl_eval.py compare \
  --sort-by-kl /content/qwen4-deploy/kl_eval/results/kl_*.json \
  --markdown-output /content/qwen4-deploy/kl_eval/results/kl_compare.md
```

**G4 实测参考基准（助手 token，BF16 基准 PPL：`2.347` All / `2.744` ZH / `2.009` EN；完整原始汇总见 [`reports/kl_results/kl_compare.md`](./reports/kl_results/kl_compare.md)，28 组配置完整可视化见 [`reports/qwen4_35b_a3b_g4_comparison.html`](./reports/qwen4_35b_a3b_g4_comparison.html)）**：

| 量化方案 | 引擎模式 | ZH KL | EN KL | 总 KL (`est ± SE`) | Think / NoThink KL | Top-1 % | ΔPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-Q8_K_XL` | `llama.cpp (full-vocab)` | `0.02014` | `0.01285` | `0.01649 ± 0.00121` | `0.01553 / 0.01719` | `97.20%` | `+0.000` |
| `UD-Q6_K_XL` | `llama.cpp (full-vocab)` | `0.02124` | `0.01521` | `0.01822 ± 0.00132` | `0.01757 / 0.01869` | `96.96%` | `-0.002` |
| 官方 `FP8` (`BF16 KV`) | `vLLM (K=256, c=1)` | `0.02691` | `0.01749` | `0.02219 ± 0.00158` | `0.02101 / 0.02305` | `96.40%` | `+0.005` |
| 官方 `FP8` (`FP8 KV`) | `vLLM (K=256, c=1)` | `0.02690` | `0.01764` | `0.02226 ± 0.00163` | `0.02162 / 0.02272` | `96.56%` | `+0.005` |
| Basalt `NVFP4` (`fp16 KV`) | `basalt (top-256)` | `0.03855` | `0.02830` | `0.03341 ± 0.00218` | `0.03359 / 0.03328` | `95.64%` | `-0.004` |
| Basalt `NVFP4` (`int8 KV`) | `basalt (top-256)` | `0.03999` | `0.02855` | `0.03426 ± 0.00226` | `0.03454 / 0.03405` | `95.47%` | `+0.004` |
| `JMNI-NVFP4-Hybrid` (W4A4) | `vLLM (K=256, c=1)` | `0.06743` | `0.04254` | `0.05495 ± 0.00379` | `0.05034 / 0.05833` | `93.99%` | `-0.022` |
| `LIL-NVFP4` (W4A4) | `vLLM (K=256, c=1)` | `0.06723` | `0.04649` | `0.05683 ± 0.00394` | `0.05224 / 0.06019` | `93.61%` | `-0.004` |

**指标解读要点**：

- **`kl_lower` vs `kl_est`**：`kl_lower` 是基于数据处理不等式（DPI）的严格非负下界（分布完全相同时恒为 `0.00000`）；`kl_est` 对未进入候选 Top-K 的尾部概率做了保守下界补全，两者差值应极小（`< 0.0005`）且 `Match Cov >= 99.8%`。
- **`±SE`（对话级聚类自助标准误）**：判断两个量化配置差异是否统计显著，应比较差值是否超出 `±SE`（例如 FP8 KV 相对 BF16 KV 仅 `+0.00007`，统计上不可区分）。
- **ZH / EN 与 Think / NoThink 切片**：因中文熵高于英文（BF16 PPL `2.744` vs `2.009`），中文 KL 正常为英文的 `1.36×–1.58×`；若某一量化格式的 `ZH/EN` 比值显著高出该区间（如 `> 1.8×`）或 `Think KL` 异常放大，表明其 Engram PLE 或思考路径量化存在特定语种/推理退化。

---

## 6. 常见故障排查速查

| 现象 | 常见根因 | 处置方法 |
| :--- | :--- | :--- |
| `colab` 命令返回 `401` / `403` | OAuth2 令牌过期或 ADC 缺少 `userinfo.email` / `colaboratory` scope | 运行 `colab whoami` 检查 scope 与过期时间，重新授权（非 `colab auth`） |
| `colab new` 返回 `503` 或超时 | 服务端已分配但本地未落盘，残留 `[?]` 孤立计费实例 | 运行 `colab sessions` 核对 `endpoint`，确认归属后用 `Client.unassign(endpoint)` 释放 |
| SSH 握手返回 HTTP `429` | 单实例并发 SSH 隧道超过上限或服务端残留孤立 `sshd` 子进程 | 单机改用 `ssh -fNM g4` 复用连接；残留时执行 `colab ssh --force` 或经 Kernel 运行 `pkill -P $(pgrep -o -x sshd)` |
| 多会话 `colab ssh` 串机 | 本地全局 `ControlMaster` 复用 `root@colab-runtime` 套接字 | 传 `-o ControlMaster=no -o ControlPath=none` 与独立主机名 `root@<session>-isolated` |
| 实例运行 90～180 分钟后消失 | 仅用 SSH 绕过了 TFE `/keep-alive/` 与 Jupyter Kernel `last_activity` | 开启 `agy-colab-panel` 4 分钟独立保活或部署第 2.2 节三层定时保活 |
| 容器约 20 小时后 `/` 被清空 | 触发 Colab 单次运行时绝对时长回收 | 按第 2.3 节 5 分钟重建清单从本技能脚本重新部署 |
| Basalt `C=8` 卡死 60s 报退出码 `70` | 使用了存在 `verify window` 死锁的 `v0.7.1` 预编译版 | 源码编译 `jesdga95/basalt` `main >= 889c97f7b` 并使用 `--max-running 16` |
| Basalt 思考输出在 ~500 tokens 被提前截断或 `top_k` 无效 | 未关闭默认 `--answer-room auto` 或未启用 `--more-samplers on` | 启动参数必须包含 `--answer-room 0 --more-samplers on` |
| 公网 Cloudflare URL 返回 `403` / `400` Host 错误 | Basalt 未放行公网隧道域名 | 启动参数添加 `--allowed-host ".trycloudflare.com"`（或对应自定义域名） |
| vLLM 启动报 FlashInfer 不可用 | `PATH` 中缺少 venv 内 `ninja` 或未设 `CUDA_HOME` | 导出 `PATH="/opt/envs/vllm-qwen4/bin:$PATH" CUDA_HOME=/usr/local/cuda` |
| vLLM KL 评测相对自检出现非零漂移 | 未关闭前缀缓存或 `concurrency > 1` 触发批量预填充打包漂移 | 提取参考与打分均加 `--max-num-seqs 1 --no-enable-prefix-caching` 与 `--concurrency 1` |

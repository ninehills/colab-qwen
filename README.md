# colab-qwen

面向 Google Colab G4（`NVIDIA RTX PRO 6000 Blackwell Server Edition`，`sm_120`，`95.6 GiB` VRAM，Driver `580.82.07`，CUDA `13.0`）的 `Qwen4-35B-A3B` 1M 原生上下文部署技能、运维脚本、Agent 基准测试工具与量化 KL 散度评测套件。

完整操作规范（Colab CLI 认证、G4 实例申请、SSH 单通道复用、三层独立保活、20 小时容器回收 5 分钟重建及故障排查）见 [`SKILL.md`](./SKILL.md)。

## 核心实测摘要

测试对象为 `Qwen4-35B-A3B`（总参数 `56.8B`：`35B` MoE + `20.5B` Engram PLE + `2B` MTP），官方配置原生声明 `max_position_embeddings: 1048576`（1M 上下文，无需 YaRN 或 `rope_scaling`）。完整 28 组受控配置横向对比见交互式离线报告 [`reports/qwen4_35b_a3b_g4_comparison.html`](./reports/qwen4_35b_a3b_g4_comparison.html)。

### 1M 生产部署方案对比（Colab G4 单卡）

| 指标 | 主方案：`Basalt main` (`>= 889c97f7b`) | 备选方案：`vLLM 0.35.0rc1+` 官方 FP8 |
| :--- | :--- | :--- |
| 权重与精度 | `jesdga/Qwen4-35B-A3B-Basalt`（W4A16 NVFP4 + `IQ4_NL` RAM PLE，32.03 GiB） | `Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 + CPU Engram 卸载，~57 GiB） |
| 投机解码 | DFlash2（内置草稿头） | 原生 MTP `k=3`（`index_share_for_mtp_iteration=true`） |
| 上下文与 KV 容量 | `1,048,576` tokens；弹性 `int8` KV `7.92M` tokens（`7.56× @ 1M`） | `1,048,576` tokens；`FP8` KV + Indexer KV `3.88M` tokens（`3.70× @ 1M`） |
| 启动与空闲显存 | 加载 `8.2s`，空闲 `22.8 GiB` VRAM | 约 `2–3 min`，`gpu_memory_utilization=0.92` |
| 7 轮编程 Agent 轨迹 | `504–636.5 tok/s`（连续 3 轮全场景回归零死锁/零泄漏） | `301.3 tok/s` |
| 65K 热前缀解码 | `383–431 tok/s` | 块级自动前缀缓存热 TTFT `71–90 ms` |
| Burst `C=8` 聚合吞吐 | `625–670 tok/s`（单请求 p50 `148–155 tok/s`） | `578.5 tok/s`（p95 TTFT `3.04s`） |
| >200K 长上下文验证 | `218,196` tokens 探针 `TTFT 7.00s`、解码 `901.2 tok/s`，精确命中 | 原生支持 `1,048,576` 长度 |
| 量化 KL 散度（vs BF16） | `0.03426 ± 0.00226`（`int8` KV）/ `0.03341`（`fp16` KV），Top-1 `95.47%` | `0.02226 ± 0.00163`（`FP8` KV）/ `0.02219`（`BF16` KV），Top-1 `96.56%` |
| 协议支持 | OpenAI `/v1/*` + 原生 Anthropic `/v1/messages` + `/metrics` | OpenAI `/v1/*` |

> `Basalt` 必须从 `jesdga95/basalt` `main >= 889c97f7b` 源码编译（修复了 `v0.7.1` 在 1M 上下文 `C=8` 并发下的 `verify window` 死锁），并显式配置 `--answer-room 0 --more-samplers on --max-running 16`。

### UltraData-SFT 中英文量化 KL 散度汇总

评测基于 `openbmb/UltraData-SFT-2605` 80 条中英文预分词对话（40 中文 + 40 英文，共 `25,988` 助手 tokens；参考基线为确定性 `Qwen/Qwen4-35B-A3B` BF16 Top-256 分布，覆盖 `99.91%` 概率质量）。完整汇总表与各配置 JSON 原始数据见 [`reports/kl_results/kl_compare.md`](./reports/kl_results/kl_compare.md)。

| 量化方案 | 引擎模式 | ZH KL | EN KL | 总 KL (`± SE`) | Top-1 匹配率 | ΔPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `UD-Q8_K_XL` | `llama.cpp (full-vocab)` | `0.02014` | `0.01285` | `0.01649 ± 0.00121` | `97.20%` | `+0.000` |
| `UD-Q6_K_XL` | `llama.cpp (full-vocab)` | `0.02124` | `0.01521` | `0.01822 ± 0.00132` | `96.96%` | `-0.002` |
| 官方 `FP8` (`BF16 KV`) | `vLLM (K=256, c=1)` | `0.02691` | `0.01749` | `0.02219 ± 0.00158` | `96.40%` | `+0.005` |
| 官方 `FP8` (`FP8 KV`) | `vLLM (K=256, c=1)` | `0.02690` | `0.01764` | `0.02226 ± 0.00163` | `96.56%` | `+0.005` |
| Basalt `NVFP4` (`fp16 KV`) | `basalt (top-256)` | `0.03855` | `0.02830` | `0.03341 ± 0.00218` | `95.64%` | `-0.004` |
| Basalt `NVFP4` (`int8 KV`) | `basalt (top-256)` | `0.03999` | `0.02855` | `0.03426 ± 0.00226` | `95.47%` | `+0.004` |
| `JMNI-NVFP4-Hybrid` (W4A4) | `vLLM (K=256, c=1)` | `0.06743` | `0.04254` | `0.05495 ± 0.00379` | `93.99%` | `-0.022` |
| `LIL-NVFP4` (W4A4) | `vLLM (K=256, c=1)` | `0.06723` | `0.04649` | `0.05683 ± 0.00394` | `93.61%` | `-0.004` |

## 目录结构

```text
colab-qwen/
├── README.md                                     # 本说明文档
├── SKILL.md                                      # 完整 Agent Skill 运维、部署与评测指南
├── scripts/
│   ├── start_best_basalt_1m.sh                   # 主方案启动脚本：Basalt main 1M NVFP4 + DFlash2 + int8 KV
│   ├── start_fallback_vllm_fp8_1m.sh             # 备选方案启动脚本：vLLM 官方 FP8 1M + MTP k=3
│   ├── start_publish_tunnel.sh                   # Cloudflare Quick Tunnel 公网 HTTPS 发布脚本
│   ├── bench_agent.py                            # 零依赖 Agent 负载、质量门禁与跨槽隔离评测脚本
│   ├── kl_eval.py                                # 量化 KL 散度评测工具（vLLM / SGLang / Basalt / llama.cpp）
│   └── llama_kl_project.cpp                      # GGUF 全词表精确 KL 投影器（链接 libllama.so）
├── assets/
│   └── ultradata_sft_zh_en.jsonl                 # UltraData-SFT-2605 80 条中英文预分词评测语料（Apache-2.0）
└── reports/
    ├── qwen4_35b_a3b_g4_comparison.html          # 28 组受控配置交互式横向对比报告（单文件离线可用）
    └── kl_results/
        ├── kl_compare.md                         # KL 散度横向汇总 Markdown 表
        └── kl_Q*.json                            # Q0–Q6 各量化配置完整 KL / PPL / Top-K JSON 明细
```

## 快速开始

### 1. 作为 Agent Skill 使用

将本仓库放置于项目的 `.agents/skills/colab-qwen` 目录下即可被支持 Agent Skills 规范的编码代理自动发现：

```bash
git clone https://github.com/ninehills/colab-qwen.git .agents/skills/colab-qwen
```

### 2. 部署 1M 上下文推理服务（G4 实例）

在完成 SSH 配置（见 [`SKILL.md`](./SKILL.md) 第 1–3 节）后，同步脚本至 G4 并启动服务：

```bash
# 同步脚本与评测语料至远端 G4
tar -cf - -C scripts start_best_basalt_1m.sh start_fallback_vllm_fp8_1m.sh start_publish_tunnel.sh bench_agent.py \
  | ssh g4 'mkdir -p /content/qwen4-deploy/{models,bin,logs,results,kl_eval} && tar -xf - -C /content/qwen4-deploy && chmod +x /content/qwen4-deploy/*.sh /content/qwen4-deploy/bench_agent.py'
tar -cf - -C scripts kl_eval.py llama_kl_project.cpp \
  | ssh g4 'tar -xf - -C /content/qwen4-deploy/kl_eval && chmod +x /content/qwen4-deploy/kl_eval/kl_eval.py'
tar -cf - -C assets ultradata_sft_zh_en.jsonl \
  | ssh g4 'tar -xf - -C /content/qwen4-deploy/kl_eval'

# 生成本地高熵 API 密钥（chmod 600，切勿提交到仓库）
ssh g4 'umask 077 && printf "qwen4-key-%s\n" "$(openssl rand -hex 16)" > /content/qwen4-deploy/.api_key && chmod 600 /content/qwen4-deploy/.api_key'

# 启动主方案（Basalt 1M）与可选公网 HTTPS 隧道
ssh g4 'tmux new-session -d -s qwen4-server "/content/qwen4-deploy/start_best_basalt_1m.sh"'
ssh g4 'tmux new-session -d -s qwen4-tunnel "/content/qwen4-deploy/start_publish_tunnel.sh"'
```

如需切换为官方 FP8 备选方案，在停止 `qwen4-server` 后改用 [`scripts/start_fallback_vllm_fp8_1m.sh`](./scripts/start_fallback_vllm_fp8_1m.sh) 启动。

### 3. 运行评测脚本

```bash
# 本地零 GPU 自检 KL 评测工具
python3 scripts/kl_eval.py self-test

# 对运行中的服务执行快速 Agent 冒烟基准（--scenarios all 执行完整回归）
python3 scripts/bench_agent.py \
  --base-url http://127.0.0.1:8710/v1 \
  --api-key "<API_KEY>" \
  --model Qwen4-35B-A3B \
  --tag basalt-1m-quick --quick \
  --temperature 1.0 --top-p 0.95 --seed 42 \
  --extra-body '{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}' \
  -o results/basalt_1m_quick.json --markdown-output results/basalt_1m_quick.md
```

各评测参数的完整说明（含 BF16 参考提取、vLLM `c=1` 约束、Basalt/llama.cpp KL 打分及 >200K 长上下文大海捞针脚本）请参阅 [`SKILL.md`](./SKILL.md)。

## 许可与数据说明

- 评测语料 [`assets/ultradata_sft_zh_en.jsonl`](./assets/ultradata_sft_zh_en.jsonl) 采样自 `openbmb/UltraData-SFT-2605`（Apache-2.0）。
- 本仓库不包含任何模型权重文件、API 密钥、个人凭据或私有实例地址。

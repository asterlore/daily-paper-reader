# DPR Windows 本地运行：Ollama GPU Embedding

本方案**不需要 Tailscale、不需要自建 GitHub Runner，也不要求电脑开放端口**。在 Windows PowerShell 7 上运行完整 DPR：arXiv 抓取 → BM25 → 本地 Ollama BGE-M3 Embedding → RRF → 原有 Reranker → DeepSeek 评分 → 推荐与日报生成。

已经合并的 PR #7 提供 BGE-M3 接口；PR #8 的 Tailscale 方案已关闭、未合并。GitHub Actions 原来的云端定时运行不受影响。

## 第一次准备（仅一次）

安装 Python 3.11+、Git、Windows Ollama。你已经有 `bge-m3:latest`，并确认它使用 100% GPU，返回 1024 维向量。

如果尚未克隆代码：

~~~powershell
git clone https://github.com/asterlore/daily-paper-reader.git
cd daily-paper-reader
~~~

PR 还未合并时可直接切换分支测试：

~~~powershell
git fetch origin feat/windows-local-dpr-ollama-runner
git switch --track origin/feat/windows-local-dpr-ollama-runner
~~~

首次运行：创建 `.venv`，安装 DPR 完整流程所需依赖，并启动默认的 10 天、`en-de` 检索：

~~~powershell
.\scripts\run_dpr_local.ps1 -Setup -Days 10
~~~

以后直接运行，无须再次安装：

~~~powershell
.\scripts\run_dpr_local.ps1 -Days 10
~~~

使用 `-Setup` 只在首次建立环境、或者更新依赖时需要。脚本不会安装 Hugging Face 本地推理模型；Embedding 用已装好的 Ollama BGE-M3。**Reranker 和 DeepSeek 仍会使用你原先配置的远程服务，需保留网络和 API 凭据。**

## 正式检索：30 天按 10 天分片

~~~powershell
.\scripts\run_dpr_local.ps1 -Days 30 -TimeShards
~~~

默认参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `-Days` | 10 | 仅支持 1–30 天本地运行 |
| `-ProfileTag` | `en-de` | 只查询单细胞扰动预测编码器/解码器方向；传空字符串查全部 |
| `-Mode` | `auto` | 1–10 天标准，11–30 天 skims，可显式指定 standard/skims |
| `-TimeShards` | 关闭 | 勾选后 11–30 天按每 10 天独立检索与重排 |
| `-BatchSize` | 16 | 本地 BGE-M3 Embedding |
| `-AcceptanceMode` | `all` | 保留录用状态检测及 DPR≥7 特例 |
| `-OllamaUrl` | `http://localhost:11434` | 只允许本机环回地址，不访问公网 Ollama |

也能指定含首尾的 UTC 历史日期：

~~~powershell
.\scripts\run_dpr_local.ps1 -StartDate 2026-09-01 -EndDate 2026-09-30 -TimeShards
~~~

## 最轻量的验证方式

仅检查 Ollama 是否能用，不抓取论文、不调用 DeepSeek：

~~~powershell
.\scripts\run_dpr_local.ps1 -CheckOnly
~~~

仅展示实际运行命令，不访问外部服务：

~~~powershell
.\scripts\run_dpr_local.ps1 -Days 30 -TimeShards -DryRun
~~~

如果还没有创建虚拟环境，先运行一次 `-Setup -CheckOnly`。

## API Key 与配置

项目保留现有 `config.yaml`（其中已包含 `en-de` 词条）。在 Windows PowerShell 会话中设置现有 API Key 即可，例如：

~~~powershell
$env:DEEPSEEK_API_KEY = "这里填写你自己已有的 API Key"
.\scripts\run_dpr_local.ps1 -Days 30 -TimeShards
~~~

也可以将 KEY=VALUE 保存到仓库根目录的本地 `.env`；启动脚本只读取它，不执行其中的 PowerShell/Bash 表达式，不会覆盖当前终端已有的环境变量。**`.env` 已被 Git 忽略，请勿把任何真实 API Key 提交到仓库或截图。**

为减少论文筛选和日报摘要的推理 Token，**DeepSeek 默认关闭思考模式**。当前官方 Flash 模型名称为 `deepseek-flash`，不要再使用旧的 `deepseek-chat` 别名。建议在仓库根目录 `.env` 中设置：

~~~dotenv
DEEPSEEK_API_KEY=在本机填写你的真实API_Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_FILTER_MODEL=deepseek-flash
SUMMARY_MODEL=deepseek-flash
DPR_DEEPSEEK_THINKING=disabled
DPR_ARXIV_CATEGORIES=cs.AI,cs.LG,q-bio.GN,q-bio.MN,q-bio.QM
~~~

`DPR_DEEPSEEK_THINKING=disabled` 会向 DeepSeek Chat Completions 发送 `{"thinking":{"type":"disabled"}}`。如需开启思考，可明确改成 `enabled`。

如 Reranker 需要特定云端配置，继续使用你之前 GitHub Actions 中相应服务的远程 Key / Base URL 环境变量。GitHub 仓库 Secrets 不会自动复制到本机。

## 结果与发布

- **完整日报在本机生成**：报告位于 `docs/`；候选及推荐文件在 `archive/<运行日期>/`。控制台和 `logs/dpr-local-*.log` 留存运行日志（`*.log` 已被 Git 忽略）。
- **不会自动推送 GitHub**。本地生成的报告不会自动出现在 GitHub Pages 或线上 Sidebar。确认报告正确后，可审查 `git status` 和 `git diff`，手动提交、推送相关 `docs/` 和推荐结果。不要盲目提交整个 `archive/` 的 raw/filtered/rank 中间文件。
- 本地 Ollama 如果停机，**直接报错停止**，不会在流程中途偷偷换回 384 维的远程 BGE-small。查询向量和论文向量都采用 1024 维 BGE-M3，原来的 BGE-small 缓存不会被覆盖。
- GitHub Actions 原来的自动日报继续使用远程 Embedding，不依赖你的 Windows 笔记本是否在线。

## 为什么优先本地？

#42 曾在云端远程 Embedding 阶段耗时约 52 分钟。你的本机 BGE-M3 已通过 GPU、模型维度和模拟批次吞吐测试。真实论文摘要的端到端速度、检索质量仍有待实际运行验证；不能直接按模拟 104 篇/秒推算。

如要只对真实论文集做速度与 Top-K 对照，可使用已有的 `scripts/benchmark_ollama_embedding.py`。

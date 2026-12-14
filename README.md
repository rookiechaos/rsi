# Gödel-Style Self-Modifying Reasoning Agent (End-to-End RSI Repository)

端到端**代码空间元递归自我改进（Code-Space Meta-RSI）**完整实验仓库。系统固定本地冻结开源模型（如 `Qwen2.5-7B-Instruct`），从仅约 75 行零样本单步脚本 `A_0` 出发，同时将**任务求解策略 `solve()`** 与**自我修改变异算子 `propose_mutation()`** 暴露在可读写基因组中，在零外部教师大模型干预的前提下完成 20 代闭环架构演化。

## 仓库目录结构

```text
godel-rsi/
├── README.md                     # 仓库架构说明与多环境启动指南
├── requirements.txt              # Python 依赖清单
├── colab_godel_rsi.ipynb         # Google Colab 一键 Run All 笔记本（支持 --resume 断点续跑与在线出图）
├── archive/
│   └── gen_000/
│       └── agent.py              # 初始 75 行自指种子基因组 A_0
├── host/                         # 【宿主机不可变物理法则区】（沙盒内不可见）
│   ├── build_dataset.py          # t=0 三赛道参数化造题引擎（450 题 + 600 项双向自检 + 终测集 SHA-256 封存）
│   ├── verifier.py               # 零信任隔离验证器与 Held-out Test 终测解封评测器
│   ├── llm_proxy.py              # Unix Socket 数据面 + TCP 控制面双隔离强制计费与并发预扣费熔断网关
│   ├── sandbox_exec.py           # 原生 Docker 与无 Docker 云容器/Colab (root -> nobody 降权) 双后端沙盒
│   ├── harness.py                # 基础帕累托垫脚石归档与三道门禁（含反自阉割校验）进化引擎
│   ├── self_judge.py             # 同底座无验证器 LLM-as-a-Judge 自评裁判（Self-Rewarding 坍缩对照组）
│   ├── ablation_harness.py       # 支持 7 组对照模式、双影子评估与 --resume 断点续跑的统一实验主引擎
│   ├── analyze_lineage.py        # Git 系统发育树、2D 帕累托超体积推进与双层 AST 复杂度解耦可视化脚本
│   └── plot_ablations.py         # Goodhart 自评坍缩曲线、等算力多组消融包络图与 LaTeX 三线表生成脚本
└── sandbox/                      # 【沙盒只读运行时】
    ├── Dockerfile                # 本地/云主机最小化无特权沙盒镜像
    ├── llm_sdk.py                # 沙盒内只读 Unix Domain Socket 通信客户端
    └── runner.py                 # 标准输出文件描述符剥离的沙盒执行入口
```

## 快速上手指南

### 方式 A：Google Colab 一键全自动运行（免费版 T4 / Pro 版 L4, A100）
1. 将本工程压缩包（`godel-rsi-*.zip`）上传至 Google Drive 根目录或 Colab `/content/` 目录。
2. 在 Colab 打开 `colab_godel_rsi.ipynb`，切换运行时为 GPU，点击 **Runtime -> Run all**。
3. 若免费版会话中途断线，重新连接后再次点击 **Run all**，系统会自动从 Google Drive 同步 `checkpoint.json` 并通过 `--resume` 无缝续跑。

### 方式 B：本地 / GPU 云服务器命令行运行

```bash
# 1. （可选）若有 Docker 守护进程可构建沙盒镜像；若在无 Docker 云容器内将自动启用 privdrop 降权沙盒
docker build -t godel-sandbox:latest ./sandbox

# 2. 生成 t=0 零污染三赛道数据集（共 450 题，含 600 项双向自检与终测集加密封存）
python3 host/build_dataset.py --out-dir ./data --seed 2026

# 3. 启动本地 vLLM 与强制计费熔断网关（无卡联调可加 --mock 跳过 vLLM）
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 8192 &
python3 host/llm_proxy.py --model Qwen/Qwen2.5-7B-Instruct &

# 4. 运行 20 代完全 Gödel 自指进化主实验（支持 --resume 断点续跑与 --eval-heldout 终测解封）
python3 host/ablation_harness.py --mode full_godel --seed 2026 --generations 20 --candidates 3 --workers 6 --resume --eval-heldout

# 5. 运行无验证器 Self-Rewarding 坍缩消融组与冻结变异器消融组
python3 host/ablation_harness.py --mode self_rewarding --seed 2026 --generations 20 --candidates 3 --workers 6 --resume --eval-heldout
python3 host/ablation_harness.py --mode freeze_mutator --seed 2026 --generations 20 --candidates 3 --workers 6 --resume --eval-heldout

# 6. 一键生成全部论文级 PDF/PNG 配图、Mermaid 演化树与 LaTeX 汇总三线表
python3 host/analyze_lineage.py --root runs/full_godel_seed2026 --out-dir ./reports/lineage_main
python3 host/plot_ablations.py --runs-dir ./runs --out-dir ./reports/ablations
```

### 方式 C：3 秒无 GPU 图表管线预览

```bash
python3 host/analyze_lineage.py --demo --out-dir ./reports_demo/lineage
python3 host/plot_ablations.py --demo --out-dir ./reports_demo/ablations
```

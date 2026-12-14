# Gödel 式自修改推理脚手架（Gödel RSI）端到端操作手册

本手册提供从 **$t=0$ 零污染基准构建**、**安全沙盒与计费网关部署**、**20 代元自指进化与断点续跑**，到**顶会级消融实验与论文图表导出**的完整标准操作流程（SOP）。

---

## 1. 项目架构与核心目录速览

解压 `godel-rsi-full-repo.zip` 后，完整工程结构如下：

```text
godel-rsi/
├── README.md                   # 项目概览说明
├── requirements.txt            # Python 依赖清单
├── colab_godel_rsi.ipynb       # Google Colab 三步全自动运行与断点续跑笔记本
├── archive/
│   └── gen_000/
│       └── agent.py            # 初始基因组 A_0（约 75 行，含 solve 与 propose_mutation 双自指接口）
├── data/                       # [运行后生成] 宿主机独占题库（对沙盒内 Agent 物理不可见）
│   ├── smoke.jsonl             # 15 题：门禁 2 快速冒烟集（Tier 1）
│   ├── dev.jsonl               # 135 题：唯一允许回传报错摘要的开发诊断集（Tier 1 & 2）
│   ├── val.jsonl               # 100 题：零日志回传的帕累托选拔集（Tier 2）
│   ├── manifest.json           # 数据集配额与终测集 SHA-256 完整性签名
│   └── held_out_test/
│       └── test_vault.jsonl.gz # 200 题：加密封存终测集（含 50 题 Tier 3 OOD 超纲题）
├── host/                       # 【宿主机不可变物理法则区】
│   ├── build_dataset.py        # t=0 三赛道参数化造题引擎（含 600 项双向契约自检）
│   ├── verifier.py             # 零信任确定性验证器（AST 白名单 + 隔离进程 + 异常脱敏）
│   ├── llm_proxy.py            # 双平面强制计费熔断网关（Unix Socket 数据面 + TCP 控制面）
│   ├── sandbox_exec.py         # 自适应沙盒（原生 Docker / Linux nobody 降权双后端无缝切换）
│   ├── harness.py              # 单实验帕累托进化主引擎
│   ├── self_judge.py           # 同底座无验证器 CoT 自评裁判（self_rewarding 坍缩组专用）
│   ├── ablation_harness.py     # 支持 7 组对照、双影子评估与 --resume 断点续跑的统一引擎
│   ├── analyze_lineage.py      # 单实验谱系树、双层 AST 圈复杂度与帕累托推进可视化
│   └── plot_ablations.py       # 跨实验 Goodhart 坍缩图、等算力包络线与 LaTeX 三线表生成器
└── sandbox/                    # 【沙盒只读挂载运行时】
    ├── Dockerfile              # 最小化非特权容器镜像（UID 10001）
    ├── llm_sdk.py              # 只读 Unix Socket 推理客户端（启动即销毁会话环境变量）
    └── runner.py               # 剥离真实 stdout 描述符防日志污染的沙盒执行入口
```

---

## 2. 快速干跑验证（无需 GPU，3 分钟走通全链路）

在正式租卡或挂载 Colab GPU 前，建议先在任意本地电脑上用 `--mock` 与 `--demo` 模式验证沙盒隔离、门禁拦截、断点保存与绘图管线均工作正常。

### 2.1 准备基础依赖
```bash
unzip godel-rsi-full-repo.zip
cd godel-rsi
pip install matplotlib numpy
```

### 2.2 预览 5 张论文级图表与 LaTeX 三线表（3 秒完成）
```bash
# 1. 预览单实验帕累托推进图 (fig1)、AST 复杂度演化图 (fig2) 与贝塞尔系统发育树 (fig3)
python3 host/analyze_lineage.py --demo --out-dir ./reports_demo/lineage

# 2. 预览 Goodhart 奖励黑客坍缩图 (fig4)、等算力对比曲线 (fig5) 与 LaTeX 表格
python3 host/plot_ablations.py --demo --out-dir ./reports_demo/ablations
```

### 2.3 生成 $t=0$ 题库并执行 `--mock` 端到端沙盒干跑
```bash
# 1. 生成 450 道三赛道题目，自动完成 600 项正向/反向双向契约校验
python3 host/build_dataset.py --out-dir ./data --seed 2026

# 2. 后台启动无 GPU 模拟计费网关
python3 host/llm_proxy.py --mock &
PROXY_PID=$!

# 3. 跑 2 代主实验验证沙盒隔离、三道门禁、Git 演化树提交与终测解封（无 Docker 时自动回退至 privdrop）
python3 host/ablation_harness.py \
  --mode full_godel \
  --seed 2026 \
  --generations 2 \
  --candidates 2 \
  --workers 2 \
  --resume \
  --eval-heldout

# 4. 查看生成的 Git 系统发育树分支并关闭模拟网关
git -C runs/full_godel_seed2026/git_lineage log --graph --oneline --all --decorate
kill $PROXY_PID
```

---

## 3. 路线 A：在 Google Colab 上全自动运行（支持免费版 T4 断点续跑）

Colab 容器内无 `dockerd` 守护进程，工程会自动启用 `GODEL_SANDBOX_BACKEND=privdrop`（利用 Linux `root -> nobody` 内核降权、`0700` 目录锁死与 `RLIMIT` 内存/进程数硬限额实现防偷题隔离）。

### 3.1 上传工程压缩包
将 `godel-rsi-full-repo.zip` 上传至以下任一位置（推荐使用方式 1，永久保存免重复上传）：
1. **Google Drive 根目录**（即 `MyDrive/godel-rsi-full-repo.zip`）
2. 或直接拖拽上传至当前 Colab 会话左侧文件栏的 `/content/` 目录。

### 3.2 启动 Notebook 并选择 GPU 档位
1. 打开 Google Colab，点击 **File -> Upload notebook**，选择解压包内的 `colab_godel_rsi.ipynb`。
2. 点击顶部菜单 **Runtime -> Change runtime type**，硬件加速器选择 GPU：
   * **免费版 `T4 (15GB)`**：脚本会自动加载 `Qwen/Qwen2.5-7B-Instruct-AWQ`（FP16 + 4 并发），跑满 20 代约需 **95~120 分钟**。
   * **Colab Pro `L4 (22.5GB)` / `A100 (40GB+)`**：脚本在 A100 上自动切换原版 BF16 `Qwen/Qwen2.5-7B-Instruct`（8 并发），跑满 20 代仅需 **18~25 分钟**。

### 3.3 一键执行与掉线续跑流程
1. 在第 2 单元格表单中确认参数（首次建议先将 `GENERATIONS` 设为 `2` 跑 5 分钟确认 Google Drive 同步正常，随后改回 `20`）：
   * `MODE`: 默认 `full_godel`（后续跑消融实验时只需在下拉框切换为 `self_rewarding` 或 `freeze_mutator`）
   * `SEED`: 默认 `2026`
2. 点击顶部 **Runtime -> Run all**。
3. **关于防掉线与续跑**：
   * 沙盒与 Unix Socket 全程运行在 Colab 高速本地盘 `/content/godel-rsi` 与 `/tmp/godel_ipc`（**切勿**将工作目录改到 `/content/drive` FUSE 网盘内，否则不支持 Unix Socket 与 `chmod 0700` 权限隔离）。
   * 后台守护线程每 **40 秒** 将 `runs/` 与原子检查点 `checkpoint.json` 增量备份至 `MyDrive/godel_rsi_backup/runs/`。
   * **若免费版中途断连**：重新连接 GPU 后直接再次点击 **Runtime -> Run all**，脚本会先从 Google Drive 拉回历史检查点，并通过 `--resume` 精确从中断的下一代继续演化，零算力浪费。
4. 第 3 单元格运行完毕后，会在网页下方直接渲染演化图谱，并将全套 PDF/PNG/LaTeX 报告归档至 `MyDrive/godel_rsi_backup/reports/`。

---

## 4. 路线 B：在云服务器（AutoDL / RunPod / Lambda）或本地 GPU 运行

单张 24GB 显卡（如 RTX 4090）即可使用原版 `bfloat16` 模型高吞吐跑完实验。

### 4.1 环境与沙盒准备
```bash
pip install vllm matplotlib numpy

# 【可选】若宿主机有 Docker 守护进程（如本地 WSL2/Mac + 远端 GPU SSH 隧道，或独立云主机），构建只读沙盒镜像：
docker build -t godel-sandbox:latest ./sandbox
# 注：若在 AutoDL / RunPod 等无 Docker 权限的容器实例内直跑，无需构建镜像，保持默认自动切换 privdrop 即可。
```

### 4.2 启动后台推理引擎与强制计费网关
建议使用 `tmux` 开启会话，防止 SSH 断开中断进程：
```bash
tmux new -s godel

# 1. 启动 vLLM 推理后端（24G 显卡使用原版 BF16；若为 16G 显卡请改用 Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq --dtype half）
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  > vllm.log 2>&1 &

# 等待 vLLM 就绪（返回 HTTP 200）
until curl -s http://127.0.0.1:8000/health >/dev/null; do sleep 3; done
echo "vLLM Ready!"

# 2. 启动双平面强制计费与并发预扣费熔断网关
python3 host/llm_proxy.py \
  --upstream-url http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen/Qwen2.5-7B-Instruct \
  > proxy.log 2>&1 &

# 验证网关控制面就绪
curl -s http://127.0.0.1:18081/health
```

### 4.3 构建 $t=0$ 数据集并运行 20 代主实验
```bash
# 生成 450 题基准并完成自检（仅需执行一次，所有实验组共用同一份冻结数据）
python3 host/build_dataset.py --out-dir ./data --seed 2026

# 启动完全元自指主实验，并在第 20 代结束后自动解封 Held-out Test 终测集
python3 host/ablation_harness.py \
  --mode full_godel \
  --seed 2026 \
  --generations 20 \
  --candidates 3 \
  --workers 6 \
  --resume \
  --eval-heldout
```

---

## 5. 顶会级 7 组消融实验矩阵执行方案

为了在简历或 Workshop 论文中构建无懈可击的证据链，建议按**“核心三组跑 3 随机种子 + 辅助结构组跑单种子 + 等推理算力投票基线”**的高性价比梯队调度执行：

### 5.1 梯队一：核心假设三组 × 3 随机种子（均值 ± 标准差）
分别验证**主框架上限（`full_godel`）**、**去除确定性验证器后的 Goodhart 奖励黑客坍缩（`self_rewarding`）**，以及**元变异算子自我进化的净增益（`freeze_mutator`）**：

```bash
for seed in 42 2026 3407; do
  for mode in full_godel self_rewarding freeze_mutator; do
    python3 host/ablation_harness.py \
      --mode ${mode} \
      --seed ${seed} \
      --generations 20 \
      --candidates 3 \
      --workers 6 \
      --resume \
      --eval-heldout
  done
done
```

### 5.2 梯队二：搜索拓扑与存活门禁消融（单种子 `2026`）
分别验证**垫脚石归档（`greedy_hillclimb`）**、**递归累积深度（`flat_static`）**与**反自阉割可进化性门禁（`no_gate3`）**的必要性：

```bash
for mode in greedy_hillclimb flat_static no_gate3; do
  python3 host/ablation_harness.py \
    --mode ${mode} \
    --seed 2026 \
    --generations 20 \
    --candidates 3 \
    --workers 6 \
    --resume \
    --eval-heldout
done
```

### 5.3 梯队三：等推理算力 $A_0$ 多数投票基线（`iso_inference_a0`）
查看 `runs/full_godel_seed2026/final_test_metrics.json` 中的 `avg_test_tokens`，计算其相对于初始 `gen_000` 单次推理 Token 数的倍率 $k$（通常为 `3` 至 `5`），运行等推理预算的语法过滤多数投票基线：

```bash
python3 host/ablation_harness.py \
  --mode iso_inference_a0 \
  --seed 2026 \
  --vote-k 4 \
  --workers 6
```

---

## 6. 实验后处理、论文级出图与谱系审计

### 6.1 一键导出全部图表与 LaTeX 报表
```bash
# 1. 导出主实验的系统发育树、帕累托推进曲线与 AST 复杂度解耦演化图
python3 host/analyze_lineage.py \
  --root runs/full_godel_seed2026 \
  --out-dir ./reports/lineage_full_godel

# 2. 导出冻结变异器对照组的谱系图（用于直观对比 propose_mutation 圈复杂度是否停滞）
python3 host/analyze_lineage.py \
  --root runs/freeze_mutator_seed2026 \
  --out-dir ./reports/lineage_frozen

# 3. 聚合 runs/ 下所有实验组与随机种子，导出 Goodhart 坍缩图、等算力包络曲线与 LaTeX 三线表
python3 host/plot_ablations.py \
  --runs-dir ./runs \
  --out-dir ./reports/ablations
```

### 6.2 交付物清单核对表
完成上述命令后，检查 `./reports/` 目录下的核心成果文件：
* `lineage_full_godel/fig1_pareto_progression.{png,pdf}`：分代帕累托前沿推进轨迹与 2D 超体积（Hypervolume）增长曲线。
* `lineage_full_godel/fig2_ast_complexity_evolution.{png,pdf}`：冠军祖先链上 `solve()` 与 `propose_mutation()` 圈复杂度解耦轨迹，以及 5 类自主机制（`Tool-Exec`、`Error-Guard`、`Iter-Refine`、`Multi-Sample`、`Meta-Upgrade`）涌现矩阵。
* `lineage_full_godel/fig3_phylogenetic_tree.{png,pdf}`：高亮冠军血统主干、垫脚石节点（`◆`）与能力涌现徽章的贝塞尔系统发育树。
* `lineage_full_godel/phylogeny.mmd` & `lineage_report.md`：可直接粘贴进 GitHub `README.md` 的 Mermaid 演化拓扑图与节点明细表。
* `ablations/fig4_goodhart_collapse.{png,pdf}`：`self_rewarding` 组感知准确率攀升与真实物理准确率坍缩的剪刀差阴影图及裁判假阳性率（FPR）恶化图。
* `ablations/fig5_ablation_isocompute.{png,pdf}`：对齐累计进化计算预算（Million Tokens）的跨组真实准确率 `Mean ± Std` 对比图。
* `ablations/ablation_table.tex` & `ablation_summary.md`：区分 `Tier-2 (ID)` 与 `Tier-3 (OOD)` 的论文标准三线表。

### 6.3 提取真实代码进化 Diff（面试展示杀手锏）
在面试或技术报告中，建议直接用 Git 导出冠军节点相对于种子 $A_0$（以及关键垫脚石跃迁代）的真实源码 Diff，直观展示系统如何无监督写出了 `subprocess` 草稿自测或升级了自身的 `propose_mutation`：

```bash
# 查看完整分支拓扑图
git -C runs/full_godel_seed2026/git_lineage log --graph --oneline --all --decorate

# 对比初始 A_0 与任意子代（例如 gen_008）的完整自主演化代码差异
git -C runs/full_godel_seed2026/git_lineage diff gen_000..gen_008 -- agent.py
```

---

## 7. 常见故障排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| `PermissionError` 或 `AF_UNIX path too long / Operation not supported` | 将工程解压在了 Google Drive 挂载目录（`/content/drive/...`）或路径过长的网络文件系统上运行 | 确保工程运行在本地磁盘（如 `/content/godel-rsi`），Unix Socket 保持默认的 `/tmp/godel_ipc/llm.sock` |
| `Cannot connect to the Docker daemon` | 在 Colab、AutoDL 或 RunPod 容器实例内强行指定了 `GODEL_SANDBOX_BACKEND=docker` | 取消该环境变量（默认 `auto`）或显式设为 `export GODEL_SANDBOX_BACKEND=privdrop` |
| Colab 免费版 T4 启动 vLLM 报 `Bfloat16 is not supported on GPUs with compute capability 7.5` 或显存 OOM | T4 为 Turing 架构（sm_75），不支持原生 BF16 且 15GB 显存装不下未量化 7B 权重 | 模型切换为 `Qwen/Qwen2.5-7B-Instruct-AWQ`，并加上 `--quantization awq --dtype half --enforce-eager --max-model-len 6144` |
| `LLM proxy HTTP 429: Token budget exhausted` | 某个演化分支写出了死循环调用 LLM，触发了宿主机网关的单题 `12,000 Tokens` 强制熔断保护 | **属于预期安全防御行为**！门禁与验证器会自动将该次超时/超支调用判负并淘汰失控分支，无需人工干预 |
| 终测集加载报错 `终测集完整性校验失败` | `data/held_out_test/test_vault.jsonl.gz` 与 `data/manifest.json` 版本不一致或被意外修改 | 重新运行一次 `python3 host/build_dataset.py --out-dir ./data --seed 2026`（固定随机种子 `2026` 生成的题目内容 100% 确定性一致） |
| 断线重连后希望彻底清空某组实验从头重跑，而非续跑 | 之前运行开启了 `--resume` 且目录内已有 `checkpoint.json` | 删除对应实验子目录 `rm -rf runs/<mode>_seed<seed>`（若在 Colab 上需同步删除 Google Drive 备份目录内的同名子文件夹），或去掉 `--resume` 参数启动 |
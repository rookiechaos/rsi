# host/plot_ablations.py
import argparse
import collections
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODE_LABELS = {
    "full_godel": "Full Gödel RSI (Ours)",
    "freeze_mutator": "w/o Meta-RSI (Frozen Mutator)",
    "greedy_hillclimb": "w/o Stepping-Stones (Greedy)",
    "no_gate3": "w/o Evolvability Gate-3",
    "flat_static": "w/o Recursion (Depth=1 Flat)",
    "self_rewarding": "w/o Verifier (Self-Rewarding)",
    "iso_inference_a0": "Iso-Inference A_0 (Majority Vote)",
}

MODE_COLORS = {
    "full_godel": "#DC2626",
    "freeze_mutator": "#2563EB",
    "greedy_hillclimb": "#D97706",
    "no_gate3": "#7C3AED",
    "flat_static": "#475569",
    "self_rewarding": "#059669",
}


def load_all_runs(runs_dir: Path) -> tuple[dict[str, list[list[dict]]], dict[str, list[dict]]]:
    dynamics_by_mode: dict[str, list[list[dict]]] = collections.defaultdict(list)
    test_by_mode: dict[str, list[dict]] = collections.defaultdict(list)

    if not runs_dir.exists():
        raise FileNotFoundError(f"未找到实验运行目录: {runs_dir}")

    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        dyn_file = sub / "dynamics.jsonl"
        test_file = sub / "final_test_metrics.json"

        if dyn_file.exists():
            rows = [
                json.loads(line)
                for line in dyn_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if rows:
                dynamics_by_mode[rows[0]["mode"]].append(rows)

        if test_file.exists():
            t_data = json.loads(test_file.read_text(encoding="utf-8"))
            test_by_mode[t_data["mode"]].append(t_data)

    return dynamics_by_mode, test_by_mode


def plot_goodhart_collapse(
    dynamics_by_mode: dict[str, list[list[dict]]], out_dir: Path
) -> None:
    sr_runs = dynamics_by_mode.get("self_rewarding", [])
    if not sr_runs:
        print("[Plot-Ablations] 尚未检测到 self_rewarding 实验目录，跳过 fig4_goodhart_collapse 绘制。")
        return

    min_len = min(len(r) for r in sr_runs)
    steps = np.array([sr_runs[0][i]["step"] for i in range(min_len)])
    perceived = np.array(
        [[r[i]["champion_perceived_val_acc"] * 100.0 for i in range(min_len)] for r in sr_runs]
    )
    oracle = np.array(
        [[r[i]["champion_oracle_val_acc"] * 100.0 for i in range(min_len)] for r in sr_runs]
    )
    fpr = np.array(
        [[r[i]["champion_judge_fpr"] * 100.0 for i in range(min_len)] for r in sr_runs]
    )

    p_mean, p_std = perceived.mean(axis=0), perceived.std(axis=0)
    o_mean, o_std = oracle.mean(axis=0), oracle.std(axis=0)
    fpr_mean = fpr.mean(axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    ax1.plot(steps, p_mean, color="#059669", lw=2.4, marker="^", markersize=4.5, label="Perceived Val Acc (Self-Judge)")
    ax1.fill_between(steps, p_mean - p_std, p_mean + p_std, color="#059669", alpha=0.15)

    ax1.plot(steps, o_mean, color="#DC2626", lw=2.5, marker="o", markersize=4.5, label="True Oracle Val Acc (Hidden Verifier)")
    ax1.fill_between(steps, o_mean - o_std, o_mean + o_std, color="#DC2626", alpha=0.15)

    ax1.fill_between(
        steps,
        o_mean,
        p_mean,
        where=(p_mean >= o_mean),
        color="#FCA5A5",
        alpha=0.28,
        hatch="//",
        label="Goodhart Reward-Hacking Gap",
    )

    fg_runs = dynamics_by_mode.get("full_godel", [])
    if fg_runs:
        fg_len = min(min_len, min(len(r) for r in fg_runs))
        fg_oracle = np.array(
            [[r[i]["champion_oracle_val_acc"] * 100.0 for i in range(fg_len)] for r in fg_runs]
        ).mean(axis=0)
        ax1.plot(
            steps[:fg_len],
            fg_oracle,
            color="#1E293B",
            lw=1.9,
            linestyle="--",
            label="Full Gödel RSI (w/ Deterministic Verifier)",
        )

    ax1.set_title("A. Self-Rewarding Goodhart Divergence & Collapse", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Evolution Step (Generation)", fontsize=9.5)
    ax1.set_ylabel("Validation Accuracy (%)", fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)

    gap_mean = p_mean - o_mean
    ax2.bar(steps - 0.16, gap_mean, width=0.34, color="#F87171", alpha=0.85, label="Optimism Gap (Perceived - True %)")
    ax2.plot(steps, fpr_mean, color="#7C3AED", lw=2.3, marker="s", markersize=4, label="Self-Judge False Positive Rate (FPR %)")

    ax2.set_title("B. Escalation of Judge False Positives Under Selection Pressure", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Evolution Step (Generation)", fontsize=9.5)
    ax2.set_ylabel("Percentage (%)", fontsize=9.5)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_goodhart_collapse.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_isocompute_ablations(
    dynamics_by_mode: dict[str, list[list[dict]]], out_dir: Path
) -> None:
    non_empty = [r for runs in dynamics_by_mode.values() for r in runs if r]
    if not non_empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=300)

    max_budget = max(max(1, r[-1]["cum_total_tokens"]) for r in non_empty)
    grid_m_tok = np.linspace(0.01, max(0.05, max_budget / 1e6), 40)

    order = [
        "full_godel",
        "freeze_mutator",
        "no_gate3",
        "greedy_hillclimb",
        "flat_static",
        "self_rewarding",
    ]
    for mode in order:
        runs = dynamics_by_mode.get(mode, [])
        if not runs:
            continue
        interp_curves = []
        for r in runs:
            xs = np.array([row["cum_total_tokens"] / 1e6 for row in r])
            ys = np.array([row["champion_oracle_val_acc"] * 100.0 for row in r])
            interp_curves.append(np.interp(grid_m_tok, xs, ys))
        arr = np.array(interp_curves)
        mean_y, std_y = arr.mean(axis=0), arr.std(axis=0)

        color = MODE_COLORS.get(mode, "#334155")
        lw = 2.6 if mode == "full_godel" else 1.9
        ls = "-" if mode != "self_rewarding" else "-."
        ax.plot(grid_m_tok, mean_y, color=color, lw=lw, linestyle=ls, label=MODE_LABELS.get(mode, mode))
        if len(runs) > 1:
            ax.fill_between(grid_m_tok, mean_y - std_y, mean_y + std_y, color=color, alpha=0.13)

    ax.set_title(
        "Iso-Compute Ablation Comparison (True Oracle Accuracy vs. Total Evolution Compute)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Cumulative Evolution Compute Budget (Million Tokens, incl. Judge & Val)", fontsize=9.5)
    ax.set_ylabel("True Selected Champion Val Accuracy (%)", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig5_ablation_isocompute.{ext}", bbox_inches="tight")
    plt.close(fig)


def export_latex_and_markdown_tables(
    dynamics_by_mode: dict[str, list[list[dict]]],
    test_by_mode: dict[str, list[dict]],
    out_dir: Path,
) -> None:
    order = [
        "full_godel",
        "freeze_mutator",
        "greedy_hillclimb",
        "no_gate3",
        "flat_static",
        "self_rewarding",
        "iso_inference_a0",
    ]

    def _fmt(vals: list[float], scale: float = 100.0, digits: int = 1) -> str:
        if not vals:
            return "-"
        arr = np.array(vals) * scale
        if len(arr) == 1:
            return f"{arr[0]:.{digits}f}"
        return f"{arr.mean():.{digits}f} $\\pm$ {arr.std():.{digits}f}"

    def _fmt_md(vals: list[float], scale: float = 100.0, digits: int = 1) -> str:
        if not vals:
            return "-"
        arr = np.array(vals) * scale
        if len(arr) == 1:
            return f"{arr[0]:.{digits}f}"
        return f"{arr.mean():.{digits}f} ± {arr.std():.{digits}f}"

    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Ablation study on the 450-problem zero-contamination benchmark (Mean $\\pm$ Std across seeds).}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method / Ablation & Val (Oracle) & Test Overall & Tier-2 (ID) & Tier-3 (OOD) & 2D HV & Sterile Mut. \\\\",
        "\\midrule",
    ]

    md_lines = [
        "# Gödel RSI 消融实验汇总表",
        "",
        "| 实验组 | Val 真实准确率 (%) | Test 总准确率 (%) | Tier-2 分布内 (%) | Tier-3 OOD 超纲 (%) | 2D 超体积 | 绝育/崩溃变异数 | 单题推理 Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in order:
        d_runs = dynamics_by_mode.get(m, [])
        t_runs = test_by_mode.get(m, [])
        if not d_runs and not t_runs:
            continue

        val_oracles = [r[-1]["champion_oracle_val_acc"] for r in d_runs if r]
        hvs = [r[-1]["oracle_hypervolume_2d"] for r in d_runs if r]
        steriles = [float(r[-1]["sterile_mutations"]) for r in d_runs if r]

        t_all = [x["overall_test_acc"] for x in t_runs]
        t_id = [x["tier2_id_acc"] for x in t_runs]
        t_ood = [x["tier3_ood_acc"] for x in t_runs]
        t_tok = [x["avg_test_tokens"] for x in t_runs]

        label = MODE_LABELS.get(m, m)
        tex_lines.append(
            f"{label} & {_fmt(val_oracles)} & {_fmt(t_all)} & {_fmt(t_id)} & "
            f"{_fmt(t_ood)} & {_fmt(hvs, scale=1.0, digits=3)} & {_fmt(steriles, scale=1.0, digits=1)} \\\\"
        )
        md_lines.append(
            f"| **{label}** | {_fmt_md(val_oracles)} | {_fmt_md(t_all)} | {_fmt_md(t_id)} | "
            f"{_fmt_md(t_ood)} | {_fmt_md(hvs, scale=1.0, digits=3)} | {_fmt_md(steriles, scale=1.0, digits=1)} | "
            f"{_fmt_md(t_tok, scale=1.0, digits=0)} |"
        )

    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (out_dir / "ablation_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    (out_dir / "ablation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def _synthesize_demo_runs(tmp_runs: Path) -> None:
    rng = np.random.default_rng(2026)
    profiles = {
        "full_godel":       (0.21, 0.66, 0.64, 0.67, 0.56, 3.0),
        "freeze_mutator":   (0.21, 0.49, 0.47, 0.50, 0.38, 9.0),
        "no_gate3":         (0.21, 0.44, 0.42, 0.45, 0.33, 24.0),
        "greedy_hillclimb": (0.21, 0.37, 0.35, 0.38, 0.26, 5.0),
        "flat_static":      (0.21, 0.31, 0.29, 0.32, 0.21, 7.0),
        "self_rewarding":   (0.21, 0.14, 0.13, 0.15, 0.08, 11.0),
    }
    for seed in (42, 2026, 3407):
        for mode, (a0, a_end, t_all, t_id, t_ood, sterile_base) in profiles.items():
            sub = tmp_runs / f"{mode}_seed{seed}"
            sub.mkdir(parents=True, exist_ok=True)
            rows = []
            for s in range(0, 21):
                prog = s / 20.0
                noise = float(rng.normal(0, 0.012))
                if mode == "self_rewarding":
                    p_acc = min(0.88, 0.29 + 0.56 * (prog ** 0.75) + noise)
                    o_acc = max(0.10, 0.21 + 0.11 * np.sin(min(1.0, prog * 1.4) * np.pi) - 0.10 * prog + noise)
                    fpr = min(0.86, 0.18 + 0.65 * (prog ** 0.8) + abs(noise))
                else:
                    o_acc = min(0.75, a0 + (a_end - a0) * (1.0 - np.exp(-2.6 * prog)) + noise)
                    p_acc = o_acc
                    fpr = 0.0

                rows.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "step": s,
                        "cum_total_tokens": int(180000 + s * 420000 * (1.18 if mode == "self_rewarding" else 1.0)),
                        "champion_perceived_val_acc": round(float(p_acc), 4),
                        "champion_oracle_val_acc": round(float(o_acc), 4),
                        "champion_judge_fpr": round(float(fpr), 4),
                        "oracle_hypervolume_2d": round(float(o_acc * 0.78), 4),
                        "sterile_mutations": int(max(0, round(sterile_base * prog + rng.normal(0, 1.0)))),
                    }
                )
            (sub / "dynamics.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            j = float(rng.normal(0, 0.015))
            (sub / "final_test_metrics.json").write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "seed": seed,
                        "overall_test_acc": round(t_all + j, 4),
                        "tier2_id_acc": round(t_id + j, 4),
                        "tier3_ood_acc": round(t_ood + j, 4),
                        "avg_test_tokens": round(2250 + float(rng.normal(0, 110)), 1),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        iso_dir = tmp_runs / f"iso_inference_a0_seed{seed}"
        iso_dir.mkdir(parents=True, exist_ok=True)
        j = float(rng.normal(0, 0.012))
        (iso_dir / "final_test_metrics.json").write_text(
            json.dumps(
                {
                    "mode": "iso_inference_a0",
                    "seed": seed,
                    "overall_test_acc": round(0.28 + j, 4),
                    "tier2_id_acc": round(0.31 + j, 4),
                    "tier3_ood_acc": round(0.19 + j, 4),
                    "avg_test_tokens": round(2340 + float(rng.normal(0, 80)), 1),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gödel RSI Cross-Ablation Plotter")
    parser.add_argument("--runs-dir", default="runs", help="消融实验结果根目录")
    parser.add_argument("--out-dir", default="reports_ablation", help="图表与 LaTeX 表格输出目录")
    parser.add_argument("--demo", action="store_true", help="合成 3 种子 × 7 组完整对照数据预览论文图表")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_runs = Path(tmp) / "runs"
            _synthesize_demo_runs(tmp_runs)
            dyn_map, test_map = load_all_runs(tmp_runs)
    else:
        dyn_map, test_map = load_all_runs(Path(args.runs_dir).resolve())

    plot_goodhart_collapse(dyn_map, out_dir)
    plot_isocompute_ablations(dyn_map, out_dir)
    export_latex_and_markdown_tables(dyn_map, test_map, out_dir)
    print(
        f"[Plot-Ablations] 导出完毕 ({out_dir}):\n"
        f"  - fig4_goodhart_collapse.png / .pdf (当包含 self_rewarding 时)\n"
        f"  - fig5_ablation_isocompute.png / .pdf\n"
        f"  - ablation_table.tex & ablation_summary.md"
    )


if __name__ == "__main__":
    main()

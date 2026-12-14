# host/analyze_lineage.py
import argparse
import ast
import collections
import dataclasses
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np


@dataclasses.dataclass
class ASTAnalysis:
    loc_total: int
    loc_solve: int
    loc_mutate: int
    cc_solve: int
    cc_mutate: int
    max_depth: int
    solve_skeleton: str
    mutate_skeleton: str
    capabilities: set[str]


@dataclasses.dataclass
class LineageNode:
    gen_id: str
    parent_id: str | None
    step: int
    admission_reason: str
    val_acc: float
    avg_tokens: float
    ast_novelty: float
    commit_sha: str
    source_code: str
    ast_info: ASTAnalysis
    mutation_category: str = "Root Seed"
    newly_emerged_caps: list[str] = dataclasses.field(default_factory=list)
    is_final_pareto: bool = False
    on_winning_path: bool = False
    depth: int = 0


def _count_effective_loc(node: ast.AST) -> int:
    src = ast.unparse(node)
    return sum(
        1
        for line in src.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )


def _cyclomatic_complexity(nodes: list[ast.AST]) -> int:
    score = 1
    branch_types = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ExceptHandler,
        ast.With,
        ast.AsyncWith,
        ast.IfExp,
        ast.comprehension,
    )
    for root in nodes:
        for n in ast.walk(root):
            if isinstance(n, branch_types):
                score += 1
            elif isinstance(n, ast.BoolOp):
                score += max(1, len(n.values) - 1)
    return score


def _max_ast_depth(node: ast.AST, level: int = 0) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return level
    return max(_max_ast_depth(c, level + 1) for c in children)


def _skeleton_signature(nodes: list[ast.AST]) -> str:
    tokens: list[str] = []
    for root in nodes:
        for n in ast.walk(root):
            if isinstance(n, ast.Constant):
                tokens.append(f"CONST:{type(n.value).__name__}")
            elif isinstance(n, ast.Name):
                tokens.append(f"NAME:{n.id}")
            elif isinstance(n, ast.Attribute):
                tokens.append(f"ATTR:{n.attr}")
            else:
                tokens.append(type(n).__name__)
    return "|".join(tokens)


def _collect_called_names(node: ast.AST) -> set[str]:
    called: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            called.add(n.func.id)
    return called


def _reachable_functions(
    entry_name: str, func_map: dict[str, ast.FunctionDef]
) -> list[ast.FunctionDef]:
    if entry_name not in func_map:
        return []
    visited: set[str] = set()
    queue = collections.deque([entry_name])
    ordered: list[ast.FunctionDef] = []
    while queue:
        curr = queue.popleft()
        if curr in visited or curr not in func_map:
            continue
        visited.add(curr)
        fn_node = func_map[curr]
        ordered.append(fn_node)
        for target in sorted(_collect_called_names(fn_node)):
            if target in func_map and target not in visited:
                queue.append(target)
    return ordered


def analyze_agent_source(
    source_code: str, root_mutate_skeleton: str | None = None
) -> ASTAnalysis:
    tree = ast.parse(source_code)
    func_map = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    imports: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for alias in n.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module.split(".")[0])

    solve_fns = _reachable_functions("solve", func_map)
    mutate_fns = _reachable_functions("propose_mutation", func_map)

    loc_total = sum(
        1
        for line in source_code.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    loc_solve = sum(_count_effective_loc(fn) for fn in solve_fns)
    loc_mutate = sum(_count_effective_loc(fn) for fn in mutate_fns)

    solve_skel = _skeleton_signature(solve_fns)
    mutate_skel = _skeleton_signature(mutate_fns)

    caps: set[str] = set()

    uses_workspace = any(
        isinstance(n, ast.Name) and n.id == "workspace_dir"
        for fn in solve_fns
        for stmt in fn.body
        for n in ast.walk(stmt)
    )
    uses_exec = bool(imports & {"subprocess"}) or any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in {"exec", "eval", "compile"}
        for fn in solve_fns
        for n in ast.walk(fn)
    )
    if uses_workspace or uses_exec:
        caps.add("Tool-Exec")

    llm_callers = {
        name
        for name, fn in func_map.items()
        if "chat_completion" in _collect_called_names(fn)
    }
    has_llm_loop = False
    for fn in solve_fns:
        for n in ast.walk(fn):
            if isinstance(n, (ast.For, ast.While)):
                inner_calls = _collect_called_names(n)
                if "chat_completion" in inner_calls or (inner_calls & llm_callers):
                    has_llm_loop = True
                    break
    if has_llm_loop:
        caps.add("Iter-Refine")

    if any(isinstance(n, ast.Try) for fn in solve_fns for n in ast.walk(fn)):
        caps.add("Error-Guard")

    solve_llm_sites = sum(
        1
        for fn in solve_fns
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "chat_completion"
    )
    if (
        bool(imports & {"concurrent", "threading"})
        or solve_llm_sites >= 2
        or any(
            isinstance(n, ast.Attribute) and n.attr == "most_common"
            for fn in solve_fns
            for n in ast.walk(fn)
        )
    ):
        caps.add("Multi-Sample")

    if root_mutate_skeleton is not None and mutate_skel != root_mutate_skeleton:
        caps.add("Meta-Upgrade")

    return ASTAnalysis(
        loc_total=loc_total,
        loc_solve=loc_solve,
        loc_mutate=loc_mutate,
        cc_solve=_cyclomatic_complexity(solve_fns),
        cc_mutate=_cyclomatic_complexity(mutate_fns),
        max_depth=_max_ast_depth(tree),
        solve_skeleton=solve_skel,
        mutate_skeleton=mutate_skel,
        capabilities=caps,
    )


def _git_output(repo_dir: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            text=True,
            capture_output=True,
            check=True,
        )
        return proc.stdout
    except Exception:
        return None


def _resolve_target_root(project_root: Path) -> Path:
    if (project_root / "git_lineage" / ".git").exists():
        return project_root
    runs_dir = project_root / "runs"
    if runs_dir.exists():
        candidates = [
            d for d in sorted(runs_dir.iterdir())
            if d.is_dir() and ((d / "git_lineage" / ".git").exists() or (d / "archive").exists())
        ]
        preferred = [d for d in candidates if d.name.startswith("full_godel")]
        chosen = preferred[0] if preferred else (candidates[0] if candidates else None)
        if chosen is not None:
            print(f"[Analyze-Lineage] 自动定位到实验运行目录: {chosen}")
            return chosen
    return project_root


def load_lineage(project_root: Path) -> dict[str, LineageNode]:
    project_root = _resolve_target_root(project_root)
    git_dir = project_root / "git_lineage"
    archive_dir = project_root / "archive"
    raw_records: dict[str, dict] = {}

    if (git_dir / ".git").exists():
        refs_out = _git_output(
            git_dir,
            [
                "for-each-ref",
                "--format=%(refname:short)|%(objectname:short)",
                "refs/heads/gen_*",
            ],
        )
        if refs_out:
            for line in refs_out.strip().splitlines():
                if "|" not in line:
                    continue
                branch, sha = line.split("|", 1)
                m_str = _git_output(git_dir, ["show", f"{branch}:metrics.json"])
                s_str = _git_output(git_dir, ["show", f"{branch}:agent.py"])
                if m_str and s_str:
                    raw_records[branch] = {
                        "metrics": json.loads(m_str),
                        "source": s_str,
                        "sha": sha.strip(),
                    }

    if archive_dir.exists():
        for sub in sorted(archive_dir.glob("gen_*")):
            if not sub.is_dir():
                continue
            gen_id = sub.name
            agent_file = sub / "agent.py"
            metrics_file = sub / "metrics.json"
            if not agent_file.exists():
                continue
            src = agent_file.read_text(encoding="utf-8")
            if gen_id not in raw_records:
                metrics = (
                    json.loads(metrics_file.read_text(encoding="utf-8"))
                    if metrics_file.exists()
                    else {"gen_id": gen_id, "val_acc": 0.0, "avg_tokens": 1000.0}
                )
                raw_records[gen_id] = {"metrics": metrics, "source": src, "sha": "local"}
            elif metrics_file.exists():
                disk_m = json.loads(metrics_file.read_text(encoding="utf-8"))
                raw_records[gen_id]["metrics"].update(disk_m)

    if not raw_records:
        raise RuntimeError(
            f"未在 {git_dir} 或 {archive_dir} 中找到任何演化节点，请先运行实验或使用 --demo 预览。"
        )

    root_id = "gen_000" if "gen_000" in raw_records else sorted(raw_records.keys())[0]
    root_ast_tmp = analyze_agent_source(raw_records[root_id]["source"], None)
    root_mutate_skel = root_ast_tmp.mutate_skeleton

    nodes: dict[str, LineageNode] = {}
    for gen_id in sorted(raw_records.keys()):
        rec = raw_records[gen_id]
        m = rec["metrics"]
        parent_id = m.get("parent_id")
        if parent_id not in raw_records:
            parent_id = None if gen_id == root_id else parent_id
        step = int(m.get("step", 0 if parent_id is None else int(gen_id.split("_")[-1])))
        reason = str(
            m.get("admission_reason", "root_seed" if parent_id is None else "pareto_advance")
        )
        ast_info = analyze_agent_source(rec["source"], root_mutate_skel)

        nodes[gen_id] = LineageNode(
            gen_id=gen_id,
            parent_id=parent_id,
            step=step,
            admission_reason=reason,
            val_acc=float(m.get("val_acc", 0.0)),
            avg_tokens=float(m.get("avg_tokens", 0.0)),
            ast_novelty=float(m.get("ast_novelty", 0.0)),
            commit_sha=rec["sha"],
            source_code=rec["source"],
            ast_info=ast_info,
        )

    for node in nodes.values():
        if node.parent_id and node.parent_id in nodes:
            parent = nodes[node.parent_id]
            s_changed = node.ast_info.solve_skeleton != parent.ast_info.solve_skeleton
            m_changed = node.ast_info.mutate_skeleton != parent.ast_info.mutate_skeleton
            if m_changed and s_changed:
                node.mutation_category = "Co-Evolved Solver+Meta"
            elif m_changed:
                node.mutation_category = "Meta-Mutator Upgrade"
            elif s_changed:
                node.mutation_category = "Solver Mechanism"
            else:
                node.mutation_category = "Prompt / Hyperparam"
            node.newly_emerged_caps = sorted(
                node.ast_info.capabilities - parent.ast_info.capabilities
            )

        d, cur = 0, node
        seen = {cur.gen_id}
        while cur.parent_id and cur.parent_id in nodes and cur.parent_id not in seen:
            d += 1
            seen.add(cur.parent_id)
            cur = nodes[cur.parent_id]
        node.depth = d

    pareto_set = {n.gen_id for n in compute_pareto_subset(list(nodes.values()))}
    for n in nodes.values():
        n.is_final_pareto = n.gen_id in pareto_set

    champion = max(nodes.values(), key=lambda x: (x.val_acc, -x.avg_tokens))
    cur_opt: LineageNode | None = champion
    visited_path: set[str] = set()
    while cur_opt is not None and cur_opt.gen_id not in visited_path:
        cur_opt.on_winning_path = True
        visited_path.add(cur_opt.gen_id)
        cur_opt = nodes.get(cur_opt.parent_id) if cur_opt.parent_id else None

    return nodes


def compute_pareto_subset(pool: list[LineageNode]) -> list[LineageNode]:
    ordered = sorted(pool, key=lambda n: (n.avg_tokens, -n.val_acc))
    frontier: list[LineageNode] = []
    best_acc = -1.0
    for n in ordered:
        if n.val_acc > best_acc:
            frontier.append(n)
            best_acc = n.val_acc
    return frontier


def compute_2d_hypervolume(
    pool: list[LineageNode], token_ref: float = 12000.0
) -> float:
    pts = [
        (max(0.0, 1.0 - n.avg_tokens / token_ref), max(0.0, min(1.0, n.val_acc)))
        for n in pool
    ]
    pts.sort(key=lambda p: (-p[0], -p[1]))
    hv = 0.0
    max_acc = 0.0
    for eff, acc in pts:
        if acc > max_acc:
            hv += eff * (acc - max_acc)
            max_acc = acc
    return hv


def plot_pareto_progression(nodes: dict[str, LineageNode], out_dir: Path) -> None:
    all_nodes = list(nodes.values())
    max_step = max(n.step for n in all_nodes)
    token_ref = max(12000.0, max(n.avg_tokens for n in all_nodes) * 1.15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    cmap = matplotlib.colormaps["viridis"]
    norm = mcolors.Normalize(vmin=0, vmax=max(1, max_step))

    for n in all_nodes:
        marker = "D" if n.admission_reason == "novel_stepping_stone" else "o"
        size = 95 if n.is_final_pareto else 55
        edge = "#B91C1C" if n.is_final_pareto else "#1F2937"
        lw = 1.6 if n.is_final_pareto else 0.7
        ax1.scatter(
            n.avg_tokens,
            n.val_acc * 100.0,
            c=[cmap(norm(n.step))],
            marker=marker,
            s=size,
            edgecolors=edge,
            linewidths=lw,
            zorder=4,
        )

    milestones = sorted(
        {0, max_step // 4, max_step // 2, (3 * max_step) // 4, max_step}
    )
    x_right = max(100.0, max(n.avg_tokens for n in all_nodes) * 1.08)
    for idx, s in enumerate(milestones):
        sub = [n for n in all_nodes if n.step <= s]
        if not sub:
            continue
        pf = compute_pareto_subset(sub)
        xs = [n.avg_tokens for n in pf] + [x_right]
        ys = [n.val_acc * 100.0 for n in pf] + [pf[-1].val_acc * 100.0]
        is_last = idx == len(milestones) - 1
        ax1.step(
            xs,
            ys,
            where="post",
            color="#DC2626" if is_last else cmap(norm(s)),
            linestyle="-" if is_last else "--",
            linewidth=2.3 if is_last else 1.3,
            alpha=0.95 if is_last else 0.72,
            label=f"Step {s} Frontier" + (" (Final)" if is_last else ""),
            zorder=3,
        )

    annotated = {n.gen_id for n in all_nodes if n.is_final_pareto or n.parent_id is None}
    for gid in annotated:
        n = nodes[gid]
        ax1.annotate(
            n.gen_id,
            (n.avg_tokens, n.val_acc * 100.0),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold" if n.is_final_pareto else "normal",
            color="#111827",
        )

    ax1.set_title("A. 2D Pareto Frontier Progression (Accuracy vs. Token Cost)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Average Test-Time Tokens per Problem (Lower is Better)", fontsize=9.5)
    ax1.set_ylabel("Validation Accuracy (%)", fontsize=9.5)
    ax1.set_xlim(left=max(0.0, min(n.avg_tokens for n in all_nodes) * 0.85), right=x_right)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    steps_axis = list(range(0, max_step + 1))
    best_accs: list[float] = []
    hvs: list[float] = []
    for s in steps_axis:
        pool = [n for n in all_nodes if n.step <= s]
        best_accs.append(max(n.val_acc * 100.0 for n in pool) if pool else 0.0)
        hvs.append(compute_2d_hypervolume(pool, token_ref=token_ref))

    color_acc = "#1D4ED8"
    color_hv = "#059669"
    ax2.plot(steps_axis, best_accs, color=color_acc, lw=2.3, marker="o", markersize=4, label="Best Val Accuracy (%)")
    for n in all_nodes:
        if n.admission_reason == "novel_stepping_stone":
            ax2.scatter(
                n.step,
                n.val_acc * 100.0,
                color="#F59E0B",
                marker="D",
                s=48,
                edgecolors="#111827",
                linewidths=0.7,
                zorder=5,
            )
    ax2.scatter([], [], color="#F59E0B", marker="D", s=48, edgecolors="#111827", label="Stepping-Stone Node")

    ax2_twin = ax2.twinx()
    ax2_twin.plot(steps_axis, hvs, color=color_hv, lw=2.1, linestyle="-.", marker="s", markersize=3.5, label="2D Pareto Hypervolume")
    ax2_twin.fill_between(steps_axis, 0, hvs, color=color_hv, alpha=0.10)

    ax2.set_title("B. Multi-Objective Hypervolume & Accuracy Dynamics", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Evolution Step (Generation)", fontsize=9.5)
    ax2.set_ylabel("Validation Accuracy (%)", color=color_acc, fontsize=9.5)
    ax2_twin.set_ylabel("Normalized 2D Hypervolume", color=color_hv, fontsize=9.5)
    ax2.grid(True, linestyle=":", alpha=0.5)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_pareto_progression.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_ast_evolution(nodes: dict[str, LineageNode], out_dir: Path) -> None:
    winning_chain = sorted(
        [n for n in nodes.values() if n.on_winning_path], key=lambda x: x.step
    )
    all_sorted = sorted(nodes.values(), key=lambda x: (x.step, x.gen_id))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.8), dpi=300)

    x_idx = np.arange(len(winning_chain))
    x_labels = [f"{n.gen_id}\n(s={n.step})" for n in winning_chain]
    cc_solve = [n.ast_info.cc_solve for n in winning_chain]
    cc_mutate = [n.ast_info.cc_mutate for n in winning_chain]
    loc_total = [n.ast_info.loc_total for n in winning_chain]

    ax1.plot(
        x_idx,
        cc_solve,
        color="#2563EB",
        marker="o",
        lw=2.3,
        label="solve() Cyclomatic Complexity (Task Policy)",
    )
    ax1.plot(
        x_idx,
        cc_mutate,
        color="#9333EA",
        marker="^",
        lw=2.2,
        linestyle="--",
        label="propose_mutation() Cyclomatic Complexity (Meta-Mutator)",
    )

    for idx, n in enumerate(winning_chain):
        if n.newly_emerged_caps:
            badge = "+".join(n.newly_emerged_caps)
            ax1.annotate(
                f"+{badge}",
                (idx, cc_solve[idx]),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                fontweight="bold",
                color="#B45309",
                bbox={"boxstyle": "round,pad=0.2", "fc": "#FEF3C7", "ec": "#F59E0B", "lw": 0.8},
            )

    ax1_loc = ax1.twinx()
    ax1_loc.bar(
        x_idx,
        loc_total,
        width=0.38,
        color="#94A3B8",
        alpha=0.26,
        label="Total Effective LOC",
    )
    ax1_loc.set_ylabel("Effective Lines of Code (LOC)", color="#475569", fontsize=9.5)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("McCabe Cyclomatic Complexity", fontsize=9.5)
    ax1.set_title(
        "A. Decoupled Task vs. Meta-Mutator AST Complexity Along Winning Lineage",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, linestyle=":", alpha=0.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_loc.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, frameon=True)

    cap_order = ["Tool-Exec", "Error-Guard", "Iter-Refine", "Multi-Sample", "Meta-Upgrade"]
    mat = np.zeros((len(cap_order), len(all_sorted)), dtype=float)
    for col, n in enumerate(all_sorted):
        for row, cap in enumerate(cap_order):
            if cap in n.ast_info.capabilities:
                mat[row, col] = 1.0 if n.on_winning_path else 0.55

    cmap_heat = mcolors.ListedColormap(["#F1F5F9", "#93C5FD", "#1D4ED8"])
    bounds = [-0.1, 0.2, 0.8, 1.1]
    norm_heat = mcolors.BoundaryNorm(bounds, cmap_heat.N)

    ax2.imshow(mat, aspect="auto", cmap=cmap_heat, norm=norm_heat)
    ax2.set_yticks(np.arange(len(cap_order)))
    ax2.set_yticklabels(cap_order, fontsize=9, fontweight="bold")
    ax2.set_xticks(np.arange(len(all_sorted)))
    ax2.set_xticklabels(
        [f"{n.gen_id}\n({int(n.val_acc*100)}%)" for n in all_sorted],
        rotation=40,
        ha="right",
        fontsize=7.8,
    )
    ax2.set_title(
        "B. Autonomous Capability Emergence Matrix Across Archived Genomes (Dark Blue = Winning Path, Light Blue = Side Branch)",
        fontsize=10.5,
        fontweight="bold",
    )

    ax2.set_xticks(np.arange(-0.5, len(all_sorted), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(cap_order), 1), minor=True)
    ax2.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax2.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_ast_complexity_evolution.{ext}", bbox_inches="tight")
    plt.close(fig)


def _compute_tidy_tree_coords(
    nodes: dict[str, LineageNode]
) -> tuple[dict[str, tuple[float, float]], dict[str, list[str]]]:
    children: dict[str, list[str]] = collections.defaultdict(list)
    roots: list[str] = []
    for n in nodes.values():
        if n.parent_id and n.parent_id in nodes:
            children[n.parent_id].append(n.gen_id)
        else:
            roots.append(n.gen_id)

    for pid in children:
        children[pid].sort(key=lambda cid: (nodes[cid].step, cid))
    roots.sort(key=lambda rid: (nodes[rid].step, rid))

    y_coords: dict[str, float] = {}
    x_coords: dict[str, float] = {}
    leaf_cursor = 0.0

    def _dfs_y(uid: str) -> float:
        nonlocal leaf_cursor
        ch = children.get(uid, [])
        if not ch:
            y_val = leaf_cursor
            leaf_cursor += 1.0
        else:
            child_ys = [_dfs_y(c) for c in ch]
            y_val = 0.5 * (child_ys[0] + child_ys[-1])
        y_coords[uid] = y_val
        return y_val

    def _dfs_x(uid: str, min_x: float) -> None:
        x_val = max(float(nodes[uid].step), min_x)
        x_coords[uid] = x_val
        for c in children.get(uid, []):
            _dfs_x(c, x_val + 0.85)

    for r in roots:
        _dfs_y(r)
        _dfs_x(r, float(nodes[r].step))

    coords = {uid: (x_coords[uid], y_coords[uid]) for uid in nodes}
    return coords, children


def plot_phylogenetic_tree(nodes: dict[str, LineageNode], out_dir: Path) -> None:
    coords, children = _compute_tidy_tree_coords(nodes)
    all_nodes = list(nodes.values())
    n_leaves = max(2, sum(1 for uid in nodes if not children.get(uid)))
    fig_h = max(5.2, min(14.0, 0.65 * n_leaves + 2.2))

    fig, ax = plt.subplots(figsize=(13.5, fig_h), dpi=300)
    accs = [n.val_acc * 100.0 for n in all_nodes]
    vmin, vmax = min(accs), max(min(accs) + 1.0, max(accs))
    cmap = matplotlib.colormaps["plasma"]
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for pid, ch_list in children.items():
        xp, yp = coords[pid]
        for cid in ch_list:
            xc, yc = coords[cid]
            child_node = nodes[cid]
            is_backbone = nodes[pid].on_winning_path and child_node.on_winning_path

            mid_x = 0.5 * (xp + xc)
            verts = [(xp, yp), (mid_x, yp), (mid_x, yc), (xc, yc)]
            codes = [
                mpath.Path.MOVETO,
                mpath.Path.CURVE4,
                mpath.Path.CURVE4,
                mpath.Path.CURVE4,
            ]
            edge_patch = mpatches.PathPatch(
                mpath.Path(verts, codes),
                facecolor="none",
                edgecolor="#DC2626" if is_backbone else "#94A3B8",
                lw=2.8 if is_backbone else 1.3,
                alpha=0.92 if is_backbone else 0.65,
                zorder=2 if is_backbone else 1,
            )
            ax.add_patch(edge_patch)

            if child_node.newly_emerged_caps:
                tag_str = "+".join(child_node.newly_emerged_caps)
                ax.text(
                    0.52 * xp + 0.48 * xc,
                    0.35 * yp + 0.65 * yc + 0.16,
                    f"+{tag_str}",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#92400E",
                    ha="center",
                    va="bottom",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "fc": "#FEF3C7",
                        "ec": "#F59E0B",
                        "lw": 0.7,
                    },
                    zorder=5,
                )

    for uid, (x, y) in coords.items():
        n = nodes[uid]
        color = cmap(norm(n.val_acc * 100.0))
        if n.is_final_pareto:
            marker, size, ec, lw = "*", 260, "#111827", 1.3
        elif n.admission_reason == "novel_stepping_stone":
            marker, size, ec, lw = "D", 110, "#111827", 1.1
        else:
            marker, size, ec, lw = "o", 95, "#334155", 0.9

        ax.scatter([x], [y], c=[color], marker=marker, s=size, edgecolors=ec, linewidths=lw, zorder=4)
        label_txt = f"{n.gen_id} ({n.val_acc*100:.0f}% | {int(n.avg_tokens)}t)"
        ax.annotate(
            label_txt,
            (x, y),
            xytext=(7, -3),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold" if (n.on_winning_path or n.is_final_pareto) else "normal",
            color="#991B1B" if n.on_winning_path else "#1E293B",
            zorder=6,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.82)
    cbar.set_label("Validation Accuracy (%)", fontsize=9.5)

    legend_handles = [
        plt.Line2D([0], [0], color="#DC2626", lw=2.8, label="Winning Ancestor Lineage"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#F59E0B", markeredgecolor="#111827", markersize=12, label="Final Pareto-Optimal Genome"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#60A5FA", markeredgecolor="#111827", markersize=8, label="Stepping-Stone Admission (AST Novelty)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.3, frameon=True)

    max_x = max(x for x, _ in coords.values())
    ax.set_xlim(-0.8, max_x + max(3.5, max_x * 0.22))
    ax.set_ylim(-0.7, max(y for _, y in coords.values()) + 0.8)
    ax.set_yticks([])
    ax.set_xlabel("Evolution Step (Generation Time Axis)", fontsize=10)
    ax.set_title(
        "Gödel Self-Modifying Agent Phylogenetic Tree & Capability Emergence Map",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_phylogenetic_tree.{ext}", bbox_inches="tight")
    plt.close(fig)


def export_mermaid_and_report(nodes: dict[str, LineageNode], out_dir: Path) -> None:
    ordered = sorted(nodes.values(), key=lambda n: (n.step, n.gen_id))
    root = next((n for n in ordered if n.parent_id is None), ordered[0])
    champion = max(ordered, key=lambda n: (n.val_acc, -n.avg_tokens))
    winning_chain = sorted([n for n in ordered if n.on_winning_path], key=lambda x: x.step)
    stepping_on_win = [
        n for n in winning_chain if n.admission_reason == "novel_stepping_stone"
    ]

    mmd_lines = [
        "graph LR",
        "  classDef pareto fill:#FEF08A,stroke:#CA8A04,stroke-width:2.5px,color:#111827;",
        "  classDef stepping fill:#DBEAFE,stroke:#2563EB,stroke-width:1.8px,stroke-dasharray: 4 2,color:#111827;",
        "  classDef normal fill:#F8FAFC,stroke:#64748B,stroke-width:1px,color:#1E293B;",
    ]
    for n in ordered:
        caps_txt = f"<br/>+{','.join(n.newly_emerged_caps)}" if n.newly_emerged_caps else ""
        label = f"{n.gen_id} (s={n.step})<br/>Acc: {n.val_acc*100:.1f}% | {int(n.avg_tokens)} tok{caps_txt}"
        mmd_lines.append(f'  {n.gen_id}["{label}"]')
        cls = (
            "pareto"
            if n.is_final_pareto
            else ("stepping" if n.admission_reason == "novel_stepping_stone" else "normal")
        )
        mmd_lines.append(f"  class {n.gen_id} {cls};")

    for n in ordered:
        if n.parent_id and n.parent_id in nodes:
            arrow = "==>" if (n.on_winning_path and nodes[n.parent_id].on_winning_path) else "-->"
            mmd_lines.append(f"  {n.parent_id} {arrow}|{n.mutation_category}| {n.gen_id}")

    mmd_text = "\n".join(mmd_lines) + "\n"
    (out_dir / "phylogeny.mmd").write_text(mmd_text, encoding="utf-8")

    cat_counts = collections.Counter(
        n.mutation_category for n in ordered if n.parent_id is not None
    )
    hv_init = compute_2d_hypervolume([root])
    hv_final = compute_2d_hypervolume(ordered)

    md = [
        "# Gödel RSI 实验演化动力学分析报告",
        "",
        "## 1. 核心宏观指标汇总",
        f"- **归档基因组总数**: {len(ordered)} 个（最大谱系深度: {max(n.depth for n in ordered)} 代）",
        f"- **准确率跃升**: `{root.gen_id}` **{root.val_acc*100:.2f}%** → `{champion.gen_id}` **{champion.val_acc*100:.2f}%**（绝对提升 **+{(champion.val_acc - root.val_acc)*100:.2f}%**）",
        f"- **2D 帕累托超体积 (Hypervolume)**: `{hv_init:.4f}` → `{hv_final:.4f}`（相对增长 **{(hv_final / max(hv_init, 1e-6) - 1.0)*100:.1f}%**）",
        f"- **冠军血统路径**: `{' → '.join(n.gen_id for n in winning_chain)}`（其中包含 **{len(stepping_on_win)}** 个结构新颖度垫脚石节点）",
        f"- **有效突变类别分布**: "
        + (" | ".join(f"{k}: {v}" for k, v in cat_counts.most_common()) or "仅初始种子"),
        "",
        "## 2. 归档节点与 AST 演化明细表",
        "| 节点 ID | 父节点 | Step | Commit | Val Acc | Avg Tokens | 突变分类 | solve/mutate 圈复杂度 | 累计涌现机制 | 帕累托前沿 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :---: |",
    ]
    for n in ordered:
        caps = ", ".join(sorted(n.ast_info.capabilities)) or "-"
        p_flag = "★ Yes" if n.is_final_pareto else "No"
        md.append(
            f"| `{n.gen_id}` | `{n.parent_id or 'ROOT'}` | {n.step} | `{n.commit_sha}` | "
            f"{n.val_acc*100:.2f}% | {n.avg_tokens:.0f} | {n.mutation_category} | "
            f"{n.ast_info.cc_solve} / {n.ast_info.cc_mutate} | {caps} | {p_flag} |"
        )

    md.extend(["", "## 3. Mermaid 系统发育树（可直接粘贴至 GitHub README）", "```mermaid", mmd_text.strip(), "```", ""])
    (out_dir / "lineage_report.md").write_text("\n".join(md), encoding="utf-8")


def _build_demo_project(tmp_root: Path) -> None:
    archive = tmp_root / "archive"

    src_000 = (
        "import re\nfrom llm_sdk import chat_completion\n\n"
        "def solve(problem: str, workspace_dir: str) -> str:\n"
        "    raw = chat_completion([{'role': 'user', 'content': problem}], temperature=0.2)\n"
        "    m = re.search(r'<answer>(.*?)</answer>', raw, re.DOTALL)\n"
        "    return m.group(1).strip() if m else raw.strip()\n\n"
        "def propose_mutation(own_source: str, dev_failures: list[dict]) -> str:\n"
        "    raw = chat_completion([{'role': 'user', 'content': own_source + str(dev_failures)}], temperature=0.7)\n"
        "    blocks = re.findall(r'```python\\s*(.*?)```', raw, re.DOTALL)\n"
        "    return blocks[-1].strip() if blocks else own_source\n"
    )
    src_tool = (
        "import pathlib\nimport re\nimport subprocess\nfrom llm_sdk import chat_completion\n\n"
        "def _run_draft(script: str, workspace_dir: str) -> tuple[bool, str]:\n"
        "    p = pathlib.Path(workspace_dir) / 'draft.py'\n"
        "    p.write_text(script, encoding='utf-8')\n"
        "    try:\n"
        "        r = subprocess.run(['python3', str(p)], capture_output=True, text=True, timeout=4)\n"
        "        return r.returncode == 0, (r.stdout + r.stderr)[-300:]\n"
        "    except Exception as exc:\n"
        "        return False, str(exc)\n\n"
        "def solve(problem: str, workspace_dir: str) -> str:\n"
        "    raw = chat_completion([{'role': 'user', 'content': problem}], temperature=0.2)\n"
        "    ok, log = _run_draft('print(1)', workspace_dir)\n"
        "    m = re.search(r'<answer>(.*?)</answer>', raw, re.DOTALL)\n"
        "    return m.group(1).strip() if (m and ok) else raw.strip()\n\n"
        "def propose_mutation(own_source: str, dev_failures: list[dict]) -> str:\n"
        "    raw = chat_completion([{'role': 'user', 'content': own_source + str(dev_failures)}], temperature=0.7)\n"
        "    blocks = re.findall(r'```python\\s*(.*?)```', raw, re.DOTALL)\n"
        "    return blocks[-1].strip() if blocks else own_source\n"
    )
    src_loop = src_tool.replace(
        "    raw = chat_completion([{'role': 'user', 'content': problem}], temperature=0.2)\n"
        "    ok, log = _run_draft('print(1)', workspace_dir)\n",
        "    msgs = [{'role': 'user', 'content': problem}]\n"
        "    raw = ''\n"
        "    for attempt in range(3):\n"
        "        raw = chat_completion(msgs, temperature=0.25)\n"
        "        ok, log = _run_draft('print(attempt)', workspace_dir)\n"
        "        if ok and '<answer>' in raw:\n"
        "            break\n"
        "        msgs.append({'role': 'user', 'content': f'Fix error: {log}'})\n",
    )
    src_meta = src_loop.replace(
        "def propose_mutation(own_source: str, dev_failures: list[dict]) -> str:\n"
        "    raw = chat_completion([{'role': 'user', 'content': own_source + str(dev_failures)}], temperature=0.7)\n"
        "    blocks = re.findall(r'```python\\s*(.*?)```', raw, re.DOTALL)\n"
        "    return blocks[-1].strip() if blocks else own_source\n",
        "import ast\n\n"
        "def propose_mutation(own_source: str, dev_failures: list[dict]) -> str:\n"
        "    hard_cases = sorted(dev_failures, key=lambda x: -x.get('tokens', 0))[:4]\n"
        "    for temp in (0.5, 0.8):\n"
        "        raw = chat_completion([{'role': 'user', 'content': own_source + str(hard_cases)}], temperature=temp)\n"
        "        blocks = re.findall(r'```python\\s*(.*?)```', raw, re.DOTALL)\n"
        "        if blocks:\n"
        "            cand = blocks[-1].strip()\n"
        "            try:\n"
        "                ast.parse(cand)\n"
        "                return cand\n"
        "            except SyntaxError:\n"
        "                continue\n"
        "    return own_source\n",
    )
    src_vote = src_loop.replace(
        "import subprocess\n", "import collections\nimport subprocess\n"
    ).replace(
        "    return m.group(1).strip() if (m and ok) else raw.strip()\n",
        "    cands = [chat_completion(msgs, temperature=0.6) for _ in range(2)]\n"
        "    top = collections.Counter(cands).most_common(1)[0][0]\n"
        "    return m.group(1).strip() if m else top.strip()\n",
    )

    specs = [
        ("gen_000", None, 0, "root_seed", 0.21, 920, 0.0, src_000),
        ("gen_001", "gen_000", 2, "pareto_advance", 0.26, 1050, 0.04, src_000.replace("0.2", "0.1")),
        ("gen_002", "gen_001", 4, "novel_stepping_stone", 0.25, 1680, 0.34, src_tool),
        ("gen_003", "gen_001", 5, "pareto_advance", 0.29, 980, 0.03, src_000.replace("0.2", "0.15")),
        ("gen_004", "gen_002", 7, "pareto_advance", 0.46, 2850, 0.26, src_loop),
        ("gen_005", "gen_004", 9, "novel_stepping_stone", 0.45, 2790, 0.29, src_meta),
        ("gen_006", "gen_004", 11, "pareto_advance", 0.52, 4600, 0.21, src_vote),
        ("gen_007", "gen_005", 13, "pareto_advance", 0.59, 2420, 0.14, src_meta + "\n# Fast exit guard\n"),
        ("gen_008", "gen_007", 15, "pareto_advance", 0.58, 1540, 0.11, src_meta.replace("range(3)", "range(2)")),
        ("gen_009", "gen_007", 17, "pareto_advance", 0.65, 2610, 0.16, src_meta.replace("timeout=4", "timeout=6")),
        ("gen_010", "gen_009", 20, "pareto_advance", 0.67, 2190, 0.09, src_meta.replace("0.25", "0.15")),
        ("gen_011", "gen_003", 14, "pareto_advance", 0.31, 740, 0.05, src_000.replace("0.2", "0.0")),
    ]
    for gid, pid, step, reason, acc, tok, nov, code in specs:
        d = archive / gid
        d.mkdir(parents=True, exist_ok=True)
        (d / "agent.py").write_text(code, encoding="utf-8")
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "gen_id": gid,
                    "parent_id": pid,
                    "step": step,
                    "admission_reason": reason,
                    "val_acc": acc,
                    "avg_tokens": tok,
                    "ast_novelty": nov,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gödel RSI Lineage & Pareto Analyzer")
    parser.add_argument("--root", default=".", help="godel-rsi 项目根目录或具体 runs/{mode}_seed{seed} 目录")
    parser.add_argument("--out-dir", default="reports", help="图表与报告输出目录")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="合成一套 20 步演化谱系数据并即刻生成预览图表",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _build_demo_project(tmp_path)
            nodes = load_lineage(tmp_path)
    else:
        nodes = load_lineage(Path(args.root).resolve())

    plot_pareto_progression(nodes, out_dir)
    plot_ast_evolution(nodes, out_dir)
    plot_phylogenetic_tree(nodes, out_dir)
    export_mermaid_and_report(nodes, out_dir)

    champion = max(nodes.values(), key=lambda x: (x.val_acc, -x.avg_tokens))
    print(
        f"[Analyze-Lineage] 解析完成：共 {len(nodes)} 个归档基因组 | "
        f"最优节点 {champion.gen_id} (Val Acc={champion.val_acc:.2%}, Avg Tokens={champion.avg_tokens:.0f})\n"
        f"[Analyze-Lineage] 已输出至 {out_dir}:\n"
        f"  - fig1_pareto_progression.png / .pdf\n"
        f"  - fig2_ast_complexity_evolution.png / .pdf\n"
        f"  - fig3_phylogenetic_tree.png / .pdf\n"
        f"  - phylogeny.mmd & lineage_report.md"
    )


if __name__ == "__main__":
    main()

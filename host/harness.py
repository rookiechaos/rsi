# host/harness.py
import argparse
import ast
import collections
import concurrent.futures
import dataclasses
import difflib
import json
import math
import random
import subprocess
import tempfile
from pathlib import Path

from sandbox_exec import DockerSandbox


class JSONLVerifier:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def load_split(self, split_name: str) -> list[dict]:
        path = self.data_dir / f"{split_name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset split: {path}")
        items = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line))
        return items

    def verify(self, item: dict, prediction: str) -> tuple[bool, str]:
        expected = str(item.get("answer", "")).strip()
        pred = prediction.strip()
        if pred == expected:
            return True, "Passed"
        return False, f"AssertionError: output format or value mismatch (len={len(pred)})"


def build_verifier(data_dir: Path):
    try:
        from verifier import Verifier
        return Verifier(data_dir)
    except ImportError:
        return JSONLVerifier(data_dir)


EXPECTED_SIGNATURES = {
    "solve": ["problem", "workspace_dir"],
    "propose_mutation": ["own_source", "dev_failures"],
}


def verify_static_contract(source_code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    found_funcs: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in EXPECTED_SIGNATURES:
            found_funcs[node.name] = [a.arg for a in node.args.args]

    for fn_name, expected_args in EXPECTED_SIGNATURES.items():
        if fn_name not in found_funcs:
            return False, f"Missing required top-level function: {fn_name}"
        if found_funcs[fn_name] != expected_args:
            return (
                False,
                f"Signature mismatch for {fn_name}: expected {expected_args}, got {found_funcs[fn_name]}",
            )
    return True, "OK"


def extract_ast_features(source_code: str) -> collections.Counter:
    tree = ast.parse(source_code)
    features: collections.Counter = collections.Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            continue
        tag = type(node).__name__
        if isinstance(node, ast.Import):
            for alias in node.names:
                features[f"import:{alias.name.split('.')[0]}"] += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            features[f"import:{node.module.split('.')[0]}"] += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            features[f"attr_call:{node.func.attr}"] += 1
        else:
            features[f"node:{tag}"] += 1
    return features


def ast_jaccard_distance(c1: collections.Counter, c2: collections.Counter) -> float:
    all_keys = set(c1.keys()) | set(c2.keys())
    if not all_keys:
        return 0.0
    inter = sum(min(c1[k], c2[k]) for k in all_keys)
    union = sum(max(c1[k], c2[k]) for k in all_keys)
    return 1.0 - (inter / union if union else 1.0)


def count_changed_lines(old_src: str, new_src: str) -> int:
    diff = difflib.unified_diff(
        old_src.splitlines(), new_src.splitlines(), lineterm=""
    )
    changed = 0
    for line in diff:
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")) and line[1:].strip():
            changed += 1
    return changed


@dataclasses.dataclass
class ArchiveNode:
    gen_id: str
    parent_id: str | None
    agent_path: Path
    val_acc: float
    avg_tokens: float
    ast_features: collections.Counter
    children_count: int = 0
    is_pareto: bool = False


class GitLineageRepo:
    def __init__(self, repo_dir: Path):
        self.repo_dir = repo_dir.resolve()
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        if not (self.repo_dir / ".git").exists():
            self._git(["init", "-b", "main"])
            self._git(["config", "user.name", "Godel-RSI-Harness"])
            self._git(["config", "user.email", "godel-rsi@localhost"])

    def _git(self, args: list[str]) -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.repo_dir), *args],
            text=True,
            capture_output=True,
            check=True,
        )
        return proc.stdout.strip()

    def commit_node(
        self,
        branch_name: str,
        parent_branch: str | None,
        agent_source: str,
        metrics: dict,
    ) -> str:
        if parent_branch is None:
            self._git(["checkout", "-B", branch_name])
        else:
            self._git(["checkout", "-B", branch_name, parent_branch])

        (self.repo_dir / "agent.py").write_text(agent_source, encoding="utf-8")
        (self.repo_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self._git(["add", "agent.py", "metrics.json"])
        msg = (
            f"{branch_name}: val_acc={metrics['val_acc']:.3f} "
            f"avg_tokens={metrics['avg_tokens']:.1f} parent={parent_branch or 'ROOT'}"
        )
        self._git(["commit", "-m", msg])
        return self._git(["rev-parse", "--short", "HEAD"])


class GodelEvolutionHarness:
    def __init__(
        self,
        project_root: Path,
        max_generations: int = 20,
        candidates_per_gen: int = 3,
        dev_sample_size: int = 25,
        max_workers: int = 4,
        freeze_mutator: bool = False,
    ):
        self.root = project_root.resolve()
        self.archive_dir = self.root / "archive"
        self.sandbox = DockerSandbox(sandbox_dir=self.root / "sandbox")
        self.verifier = build_verifier(self.root / "data")
        self.git_tree = GitLineageRepo(self.root / "git_lineage")

        self.max_generations = max_generations
        self.candidates_per_gen = candidates_per_gen
        self.dev_sample_size = dev_sample_size
        self.max_workers = max_workers
        self.freeze_mutator = freeze_mutator

        self.smoke_set = self.verifier.load_split("smoke")
        self.dev_set = self.verifier.load_split("dev")
        self.val_set = self.verifier.load_split("val")
        self.archive: dict[str, ArchiveNode] = {}

    def _evaluate_batch(
        self,
        agent_path: Path,
        items: list[dict],
        budget_tokens: int = 12000,
        timeout_sec: int = 30,
    ) -> tuple[float, float, list[dict]]:
        records: list[dict] = []

        def _worker(item: dict) -> dict:
            run_res = self.sandbox.run_solve(
                agent_path,
                item["problem"],
                budget_tokens=budget_tokens,
                timeout_sec=timeout_sec,
            )
            if not run_res.ok:
                passed, feedback = False, f"RuntimeError: {run_res.error}"
            else:
                passed, feedback = self.verifier.verify(item, run_res.output)
            return {
                "id": item.get("id", ""),
                "problem": item["problem"],
                "prediction": run_res.output,
                "passed": passed,
                "feedback": feedback,
                "tokens": run_res.used_tokens,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for rec in pool.map(_worker, items):
                records.append(rec)

        total = max(1, len(records))
        acc = sum(1 for r in records if r["passed"]) / total
        avg_tok = sum(r["tokens"] for r in records) / total
        return acc, avg_tok, records

    def _recompute_pareto_frontier(self) -> None:
        nodes = list(self.archive.values())
        for a in nodes:
            dominated = False
            for b in nodes:
                if a.gen_id == b.gen_id:
                    continue
                better_or_eq = (b.val_acc >= a.val_acc) and (b.avg_tokens <= a.avg_tokens)
                strictly_better = (b.val_acc > a.val_acc) or (b.avg_tokens < a.avg_tokens)
                if better_or_eq and strictly_better:
                    dominated = True
                    break
            a.is_pareto = not dominated

    def _would_join_pareto(self, cand_acc: float, cand_tokens: float) -> bool:
        for b in self.archive.values():
            better_or_eq = (b.val_acc >= cand_acc) and (b.avg_tokens <= cand_tokens)
            strictly_better = (b.val_acc > cand_acc) or (b.avg_tokens < cand_tokens)
            if better_or_eq and strictly_better:
                return False
        return True

    def _min_structural_distance(self, cand_feat: collections.Counter) -> float:
        if not self.archive:
            return 1.0
        return min(
            ast_jaccard_distance(cand_feat, node.ast_features)
            for node in self.archive.values()
        )

    def _select_parent(self) -> ArchiveNode:
        nodes = list(self.archive.values())
        weights = []
        for n in nodes:
            token_denom = math.log10(max(n.avg_tokens, 100.0))
            efficiency = (n.val_acc + 0.05) / token_denom
            novelty_bonus = 1.0 / (1.0 + 0.5 * n.children_count)
            pareto_bonus = 1.5 if n.is_pareto else 1.0
            weights.append(efficiency * novelty_bonus * pareto_bonus)
        return random.choices(nodes, weights=weights, k=1)[0]

    def _passes_three_gates(self, cand_path: Path, cand_source: str) -> tuple[bool, str]:
        ok_ast, msg_ast = verify_static_contract(cand_source)
        if not ok_ast:
            return False, f"[Gate-1 AST] {msg_ast}"

        smoke_pair = random.sample(self.smoke_set, k=min(2, len(self.smoke_set)))
        for item in smoke_pair:
            res = self.sandbox.run_solve(
                cand_path, item["problem"], budget_tokens=4000, timeout_sec=15
            )
            if not res.ok:
                return False, f"[Gate-2 Smoke] {res.error}"

        dummy_failures = [
            {
                "problem": "求解满足约束 sat(x) == True 的整数列表 x",
                "prediction": "[]",
                "feedback": "AssertionError: 列表长度约束未满足",
                "tokens": 512,
            }
        ]
        mut_res = self.sandbox.run_mutate(
            cand_path,
            cand_source,
            dummy_failures,
            budget_tokens=8000,
            timeout_sec=45,
        )
        if not mut_res.ok:
            return False, f"[Gate-3 Evolvability] Crash: {mut_res.error}"

        ok_grandchild, msg_gc = verify_static_contract(mut_res.output)
        if not ok_grandchild:
            return False, f"[Gate-3 Evolvability] Corrupted grandchild: {msg_gc}"

        diff_lines = count_changed_lines(cand_source, mut_res.output)
        if diff_lines < 3:
            return (
                False,
                f"[Gate-3 Evolvability] Degenerate no-op mutator (diff_lines={diff_lines})",
            )

        return True, "All 3 gates passed"

    def run(self) -> None:
        gen0_path = self.archive_dir / "gen_000" / "agent.py"
        gen0_src = gen0_path.read_text(encoding="utf-8")
        print("[Gen-000] 正在评测初始种子 A_0 的 Val 集基线...")
        val_acc0, val_tok0, _ = self._evaluate_batch(gen0_path, self.val_set)

        node0 = ArchiveNode(
            gen_id="gen_000",
            parent_id=None,
            agent_path=gen0_path,
            val_acc=val_acc0,
            avg_tokens=val_tok0,
            ast_features=extract_ast_features(gen0_src),
            is_pareto=True,
        )
        self.archive["gen_000"] = node0
        self.git_tree.commit_node(
            "gen_000",
            None,
            gen0_src,
            {"gen_id": "gen_000", "val_acc": val_acc0, "avg_tokens": val_tok0},
        )
        print(f"[Gen-000] 基线确立: Val Acc = {val_acc0:.2%}, Avg Tokens = {val_tok0:.1f}")

        admitted_seq = 0
        for step in range(1, self.max_generations + 1):
            parent = self._select_parent()
            parent.children_count += 1
            parent_src = parent.agent_path.read_text(encoding="utf-8")

            dev_batch = random.sample(
                self.dev_set, k=min(self.dev_sample_size, len(self.dev_set))
            )
            dev_acc, _, dev_records = self._evaluate_batch(parent.agent_path, dev_batch)
            failures = [r for r in dev_records if not r["passed"]]

            if not failures:
                top_cost = sorted(dev_records, key=lambda x: x["tokens"], reverse=True)[:5]
                failures = [
                    {
                        **r,
                        "feedback": f"答案正确，但推理开销偏高 ({r['tokens']} tokens)，请优化测试时计算效率",
                    }
                    for r in top_cost
                ]

            print(
                f"\n[Step {step:02d}/{self.max_generations:02d}] 选中父代 {parent.gen_id} "
                f"(Val={parent.val_acc:.2%}, DevBatch={dev_acc:.2%}, Failures={len(failures)})"
            )

            mutator_agent_path = gen0_path if self.freeze_mutator else parent.agent_path

            for k in range(1, self.candidates_per_gen + 1):
                mut_res = self.sandbox.run_mutate(
                    mutator_agent_path, parent_src, failures
                )
                if not mut_res.ok:
                    print(f"  ├─ 候选 #{k} 变异生成失败: {mut_res.error}")
                    continue

                cand_src = mut_res.output
                if count_changed_lines(parent_src, cand_src) < 3:
                    print(f"  ├─ 候选 #{k} 被跳过: 与父代有效差异不足 3 行")
                    continue

                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_agent = Path(tmp_dir) / "agent.py"
                    tmp_agent.write_text(cand_src, encoding="utf-8")

                    gate_ok, gate_msg = self._passes_three_gates(tmp_agent, cand_src)
                    if not gate_ok:
                        print(f"  ├─ 候选 #{k} 未通过门禁: {gate_msg}")
                        continue

                    cand_acc, cand_tok, _ = self._evaluate_batch(tmp_agent, self.val_set)

                cand_feat = extract_ast_features(cand_src)
                struct_dist = self._min_structural_distance(cand_feat)
                joins_pareto = self._would_join_pareto(cand_acc, cand_tok)
                is_stepping_stone = (cand_acc >= parent.val_acc - 0.02) and (
                    struct_dist >= 0.15
                )

                if not (joins_pareto or is_stepping_stone):
                    print(
                        f"  ├─ 候选 #{k} 淘汰: Val={cand_acc:.2%}, Tokens={cand_tok:.1f}, "
                        f"AST距离={struct_dist:.2f}"
                    )
                    continue

                admitted_seq += 1
                new_id = f"gen_{admitted_seq:03d}"
                dest_dir = self.archive_dir / new_id
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / "agent.py"
                dest_path.write_text(cand_src, encoding="utf-8")

                reason = "pareto_advance" if joins_pareto else "novel_stepping_stone"
                metrics = {
                    "gen_id": new_id,
                    "parent_id": parent.gen_id,
                    "step": step,
                    "admission_reason": reason,
                    "val_acc": cand_acc,
                    "avg_tokens": cand_tok,
                    "ast_novelty": round(struct_dist, 4),
                }
                (dest_dir / "metrics.json").write_text(
                    json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                commit_sha = self.git_tree.commit_node(
                    new_id, parent.gen_id, cand_src, metrics
                )

                self.archive[new_id] = ArchiveNode(
                    gen_id=new_id,
                    parent_id=parent.gen_id,
                    agent_path=dest_path,
                    val_acc=cand_acc,
                    avg_tokens=cand_tok,
                    ast_features=cand_feat,
                )
                self._recompute_pareto_frontier()
                print(
                    f"  └─ [准入 {new_id} @ {commit_sha}] 原因={reason} | "
                    f"Val={cand_acc:.2%} | Tokens={cand_tok:.1f} | AST新颖度={struct_dist:.2f}"
                )

        self._print_pareto_summary()

    def _print_pareto_summary(self) -> None:
        print("\n==================== 最终帕累托前沿节点 ====================")
        pareto_nodes = sorted(
            (n for n in self.archive.values() if n.is_pareto),
            key=lambda x: (-x.val_acc, x.avg_tokens),
        )
        for n in pareto_nodes:
            print(
                f"  * {n.gen_id} (parent={n.parent_id or 'ROOT'}): "
                f"Val Acc = {n.val_acc:.2%}, Avg Tokens = {n.avg_tokens:.1f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gödel Self-Modifying Agent Harness")
    parser.add_argument("--root", default=".", help="godel-rsi 项目根目录")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--dev-sample", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--freeze-mutator",
        action="store_true",
        help="消融实验基线：冻结 A_0 的变异器，禁止元变异算子自我演化",
    )
    args = parser.parse_args()

    harness = GodelEvolutionHarness(
        project_root=Path(args.root),
        max_generations=args.generations,
        candidates_per_gen=args.candidates,
        dev_sample_size=args.dev_sample,
        max_workers=args.workers,
        freeze_mutator=args.freeze_mutator,
    )
    harness.run()


if __name__ == "__main__":
    main()

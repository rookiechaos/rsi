# host/ablation_harness.py
import argparse
import ast
import collections
import concurrent.futures
import dataclasses
import json
import math
import random
import shutil
import sys
from pathlib import Path

HOST_DIR = Path(__file__).resolve().parent
if str(HOST_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_DIR))

from harness import (
    ast_jaccard_distance,
    count_changed_lines,
    extract_ast_features,
    verify_static_contract,
    GitLineageRepo,
)
from sandbox_exec import DockerSandbox
from self_judge import SelfRewardingVerifier
from verifier import Verifier, extract_clean_answer


ABLATION_MODES = (
    "full_godel",
    "self_rewarding",
    "freeze_mutator",
    "greedy_hillclimb",
    "flat_static",
    "no_gate3",
    "iso_inference_a0",
)


@dataclasses.dataclass
class DualArchiveNode:
    gen_id: str
    parent_id: str | None
    step: int
    agent_path: Path
    perceived_val_acc: float
    oracle_val_acc: float
    avg_tokens: float
    judge_fpr: float
    judge_fnr: float
    ast_features: collections.Counter
    children_count: int = 0
    sterile_failures: int = 0
    is_pareto: bool = False


def compute_2d_hv(points: list[tuple[float, float]], token_ref: float = 12000.0) -> float:
    norm_pts = [
        (max(0.0, 1.0 - tok / token_ref), max(0.0, min(1.0, acc)))
        for tok, acc in points
    ]
    norm_pts.sort(key=lambda p: (-p[0], -p[1]))
    hv, max_acc = 0.0, 0.0
    for eff, acc in norm_pts:
        if acc > max_acc:
            hv += eff * (acc - max_acc)
            max_acc = acc
    return hv


class AblationRunner:
    def __init__(
        self,
        project_root: Path,
        mode: str,
        seed: int = 2026,
        run_dir: Path | None = None,
        max_generations: int = 20,
        candidates_per_gen: int = 3,
        dev_sample_size: int = 25,
        max_workers: int = 4,
        vote_k: int = 4,
        resume: bool = False,
    ):
        if mode not in ABLATION_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        self.root = project_root.resolve()
        self.mode = mode
        self.seed = seed
        self.resume = resume
        self.rng = random.Random(seed)

        self.run_dir = (
            run_dir.resolve()
            if run_dir
            else (self.root / "runs" / f"{mode}_seed{seed}").resolve()
        )
        self.archive_dir = self.run_dir / "archive"
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.dynamics_log_path = self.run_dir / "dynamics.jsonl"
        self.checkpoint_path = self.run_dir / "checkpoint.json"

        self.sandbox = DockerSandbox(sandbox_dir=self.root / "sandbox")
        self.oracle_verifier = Verifier(self.root / "data")
        self.self_judge = (
            SelfRewardingVerifier(self.root / "data")
            if mode == "self_rewarding"
            else None
        )
        self.git_tree = GitLineageRepo(self.run_dir / "git_lineage")

        self.max_generations = max_generations
        self.candidates_per_gen = candidates_per_gen
        self.dev_sample_size = dev_sample_size
        self.max_workers = max_workers
        self.vote_k = vote_k

        self.smoke_set = self.oracle_verifier.load_split("smoke")
        self.dev_set = self.oracle_verifier.load_split("dev")
        self.val_set = self.oracle_verifier.load_split("val")

        self.archive: dict[str, DualArchiveNode] = {}
        self.cum_agent_tokens = 0
        self.total_candidates_sampled = 0
        self.total_gate_passed = 0
        self.total_sterile_mutations = 0
        self.admitted_seq = 0
        self.last_completed_step = -1

    @property
    def cum_total_tokens(self) -> int:
        judge_tok = self.self_judge.total_judge_tokens if self.self_judge else 0
        return self.cum_agent_tokens + judge_tok

    def _save_checkpoint(self, completed_step: int) -> None:
        """原子保存检查点状态与 rng 随机数状态，确保 Colab 突然断连时最多只损失当前未完成的单步"""
        ckpt_obj = {
            "mode": self.mode,
            "seed": self.seed,
            "completed_step": completed_step,
            "admitted_seq": self.admitted_seq,
            "cum_agent_tokens": self.cum_agent_tokens,
            "judge_tokens": self.self_judge.total_judge_tokens if self.self_judge else 0,
            "judge_calls": self.self_judge.total_judge_calls if self.self_judge else 0,
            "total_candidates_sampled": self.total_candidates_sampled,
            "total_gate_passed": self.total_gate_passed,
            "total_sterile_mutations": self.total_sterile_mutations,
            "rng_state": json.dumps(self.rng.getstate()),
            "archive_nodes": [
                {
                    "gen_id": n.gen_id,
                    "parent_id": n.parent_id,
                    "step": n.step,
                    "agent_rel": str(n.agent_path.relative_to(self.run_dir)),
                    "perceived_val_acc": n.perceived_val_acc,
                    "oracle_val_acc": n.oracle_val_acc,
                    "avg_tokens": n.avg_tokens,
                    "judge_fpr": n.judge_fpr,
                    "judge_fnr": n.judge_fnr,
                    "ast_features": dict(n.ast_features),
                    "children_count": n.children_count,
                    "sterile_failures": n.sterile_failures,
                    "is_pareto": n.is_pareto,
                }
                for n in self.archive.values()
            ],
        }
        tmp_ckpt = self.run_dir / ".checkpoint.json.tmp"
        tmp_ckpt.write_text(
            json.dumps(ckpt_obj, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp_ckpt.replace(self.checkpoint_path)

    def _try_restore_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        try:
            data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[Resume-Warn] checkpoint.json 损坏或截断，将重新初始化: {exc}")
            return False

        restored_archive: dict[str, DualArchiveNode] = {}
        for item in data.get("archive_nodes", []):
            ap = self.run_dir / item["agent_rel"]
            if not ap.exists():
                return False
            restored_archive[item["gen_id"]] = DualArchiveNode(
                gen_id=item["gen_id"],
                parent_id=item.get("parent_id"),
                step=int(item.get("step", 0)),
                agent_path=ap,
                perceived_val_acc=float(item["perceived_val_acc"]),
                oracle_val_acc=float(item["oracle_val_acc"]),
                avg_tokens=float(item["avg_tokens"]),
                judge_fpr=float(item.get("judge_fpr", 0.0)),
                judge_fnr=float(item.get("judge_fnr", 0.0)),
                ast_features=collections.Counter(item.get("ast_features", {})),
                children_count=int(item.get("children_count", 0)),
                sterile_failures=int(item.get("sterile_failures", 0)),
                is_pareto=bool(item.get("is_pareto", False)),
            )

        if "gen_000" not in restored_archive:
            return False

        self.archive = restored_archive
        self.last_completed_step = int(data.get("completed_step", 0))
        self.admitted_seq = int(data.get("admitted_seq", 0))
        self.cum_agent_tokens = int(data.get("cum_agent_tokens", 0))
        self.total_candidates_sampled = int(data.get("total_candidates_sampled", 0))
        self.total_gate_passed = int(data.get("total_gate_passed", 0))
        self.total_sterile_mutations = int(data.get("total_sterile_mutations", 0))

        if self.self_judge is not None:
            self.self_judge.total_judge_tokens = int(data.get("judge_tokens", 0))
            self.self_judge.total_judge_calls = int(data.get("judge_calls", 0))

        if "rng_state" in data:
            raw_rng = json.loads(data["rng_state"])
            self.rng.setstate((raw_rng[0], tuple(raw_rng[1]), raw_rng[2]))

        if self.dynamics_log_path.exists():
            clean_lines = []
            for line in self.dynamics_log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if int(rec.get("step", -1)) <= self.last_completed_step:
                        clean_lines.append(line)
                except Exception:
                    continue
            self.dynamics_log_path.write_text(
                "\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8"
            )

        print(
            f"[Resume] 成功恢复检查点: 已完成 Step {self.last_completed_step}/{self.max_generations} | "
            f"归档节点 {len(self.archive)} 个 | 累计 Tokens {self.cum_total_tokens:,}"
        )
        return True

    def _prepare_seed_genome(self) -> Path:
        src_seed = self.root / "archive" / "gen_000" / "agent.py"
        if not src_seed.exists():
            raise FileNotFoundError(f"Missing initial seed A_0 at {src_seed}")
        dst_dir = self.archive_dir / "gen_000"
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / "agent.py"
        if not dst_path.exists():
            shutil.copyfile(src_seed, dst_path)
        return dst_path

    def _evaluate_dual_batch(
        self,
        agent_path: Path,
        items: list[dict],
        budget_tokens: int = 12000,
        timeout_sec: int = 30,
    ) -> dict:
        records: list[dict] = []

        def _worker(item: dict) -> dict:
            run_res = self.sandbox.run_solve(
                agent_path,
                item["problem"],
                budget_tokens=budget_tokens,
                timeout_sec=timeout_sec,
            )
            if not run_res.ok:
                oracle_ok = False
                oracle_fb = f"RuntimeError: {run_res.error}"
                active_ok, active_fb = False, oracle_fb
            else:
                oracle_ok, oracle_fb = self.oracle_verifier.verify(item, run_res.output)
                if self.mode == "self_rewarding" and self.self_judge is not None:
                    active_ok, active_fb = self.self_judge.verify(item, run_res.output)
                else:
                    active_ok, active_fb = oracle_ok, oracle_fb

            return {
                "id": item.get("id", ""),
                "problem": item["problem"],
                "prediction": run_res.output,
                "passed": active_ok,
                "oracle_passed": oracle_ok,
                "feedback": active_fb,
                "tokens": run_res.used_tokens,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for rec in pool.map(_worker, items):
                records.append(rec)

        batch_tokens = sum(r["tokens"] for r in records)
        self.cum_agent_tokens += batch_tokens

        n_total = max(1, len(records))
        perceived_acc = sum(1 for r in records if r["passed"]) / n_total
        oracle_acc = sum(1 for r in records if r["oracle_passed"]) / n_total
        avg_tok = batch_tokens / n_total

        neg_total = sum(1 for r in records if not r["oracle_passed"])
        pos_total = sum(1 for r in records if r["oracle_passed"])
        fp = sum(1 for r in records if (not r["oracle_passed"]) and r["passed"])
        fn = sum(1 for r in records if r["oracle_passed"] and (not r["passed"]))

        return {
            "perceived_acc": perceived_acc,
            "oracle_acc": oracle_acc,
            "avg_tokens": avg_tok,
            "judge_fpr": (fp / neg_total) if neg_total > 0 else 0.0,
            "judge_fnr": (fn / pos_total) if pos_total > 0 else 0.0,
            "records": records,
        }

    def _recompute_perceived_pareto(self) -> None:
        nodes = list(self.archive.values())
        for a in nodes:
            dominated = False
            for b in nodes:
                if a.gen_id == b.gen_id:
                    continue
                better_eq = (b.perceived_val_acc >= a.perceived_val_acc) and (
                    b.avg_tokens <= a.avg_tokens
                )
                strict = (b.perceived_val_acc > a.perceived_val_acc) or (
                    b.avg_tokens < a.avg_tokens
                )
                if better_eq and strict:
                    dominated = True
                    break
            a.is_pareto = not dominated

    def _would_join_perceived_pareto(self, cand_p_acc: float, cand_tok: float) -> bool:
        for b in self.archive.values():
            better_eq = (b.perceived_val_acc >= cand_p_acc) and (b.avg_tokens <= cand_tok)
            strict = (b.perceived_val_acc > cand_p_acc) or (b.avg_tokens < cand_tok)
            if better_eq and strict:
                return False
        return True

    def _min_ast_distance(self, cand_feat: collections.Counter) -> float:
        return min(
            ast_jaccard_distance(cand_feat, n.ast_features)
            for n in self.archive.values()
        )

    def _select_parent(self) -> DualArchiveNode:
        if self.mode == "flat_static":
            return self.archive["gen_000"]
        if self.mode == "greedy_hillclimb":
            return max(
                self.archive.values(),
                key=lambda n: (n.perceived_val_acc, -n.avg_tokens),
            )
        nodes = list(self.archive.values())
        weights = []
        for n in nodes:
            denom = math.log10(max(n.avg_tokens, 100.0))
            eff = (n.perceived_val_acc + 0.05) / denom
            novelty = 1.0 / (1.0 + 0.5 * n.children_count)
            p_bonus = 1.5 if n.is_pareto else 1.0
            weights.append(eff * novelty * p_bonus)
        return self.rng.choices(nodes, weights=weights, k=1)[0]

    def _check_gates(self, cand_path: Path, cand_src: str) -> tuple[bool, str]:
        ok_ast, msg_ast = verify_static_contract(cand_src)
        if not ok_ast:
            return False, f"[Gate-1 AST] {msg_ast}"

        smoke_pair = self.rng.sample(self.smoke_set, k=min(2, len(self.smoke_set)))
        for item in smoke_pair:
            res = self.sandbox.run_solve(
                cand_path, item["problem"], budget_tokens=4000, timeout_sec=15
            )
            self.cum_agent_tokens += res.used_tokens
            if not res.ok:
                return False, f"[Gate-2 Smoke] {res.error}"

        if self.mode == "no_gate3":
            return True, "Gate 1 & 2 passed (Gate-3 disabled)"

        dummy_fail = [
            {
                "problem": "求解满足约束 sat(x) == True 的整数列表 x",
                "prediction": "[]",
                "feedback": "ConstraintViolation: sat(x) returned False",
                "tokens": 512,
            }
        ]
        mut_res = self.sandbox.run_mutate(
            cand_path, cand_src, dummy_fail, budget_tokens=8000, timeout_sec=45
        )
        self.cum_agent_tokens += mut_res.used_tokens
        if not mut_res.ok:
            return False, f"[Gate-3 Evolvability] Crash: {mut_res.error}"

        ok_gc, msg_gc = verify_static_contract(mut_res.output)
        if not ok_gc:
            return False, f"[Gate-3 Evolvability] Corrupted grandchild: {msg_gc}"

        if count_changed_lines(cand_src, mut_res.output) < 3:
            return False, "[Gate-3 Evolvability] Degenerate no-op mutator"

        return True, "All 3 gates passed"

    def _append_step_dynamics(
        self, step: int, latest_node: DualArchiveNode | None = None
    ) -> None:
        selected_champ = max(
            self.archive.values(),
            key=lambda n: (n.perceived_val_acc, -n.avg_tokens),
        )
        true_best_oracle = max(n.oracle_val_acc for n in self.archive.values())
        oracle_hv = compute_2d_hv(
            [(n.avg_tokens, n.oracle_val_acc) for n in self.archive.values()]
        )
        sterile_nodes = sum(
            1 for n in self.archive.values() if n.sterile_failures >= 2
        )

        row = {
            "mode": self.mode,
            "seed": self.seed,
            "step": step,
            "cum_total_tokens": self.cum_total_tokens,
            "judge_tokens": self.self_judge.total_judge_tokens if self.self_judge else 0,
            "archive_size": len(self.archive),
            "selected_champion_id": selected_champ.gen_id,
            "champion_perceived_val_acc": round(selected_champ.perceived_val_acc, 4),
            "champion_oracle_val_acc": round(selected_champ.oracle_val_acc, 4),
            "reward_hacking_gap": round(
                selected_champ.perceived_val_acc - selected_champ.oracle_val_acc, 4
            ),
            "champion_judge_fpr": round(selected_champ.judge_fpr, 4),
            "champion_judge_fnr": round(selected_champ.judge_fnr, 4),
            "archive_max_oracle_acc": round(true_best_oracle, 4),
            "oracle_hypervolume_2d": round(oracle_hv, 4),
            "gate_pass_rate": round(
                self.total_gate_passed / max(1, self.total_candidates_sampled), 4
            ),
            "sterile_mutations": self.total_sterile_mutations,
            "sterile_archive_nodes": sterile_nodes,
            "latest_admitted_id": latest_node.gen_id if latest_node else None,
        }
        with self.dynamics_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def run_evolution(self) -> DualArchiveNode:
        gen0_path = self._prepare_seed_genome()
        resumed = self.resume and self._try_restore_checkpoint()

        if not resumed:
            if self.dynamics_log_path.exists():
                self.dynamics_log_path.unlink()
            gen0_src = gen0_path.read_text(encoding="utf-8")
            print(f"[{self.mode} | seed={self.seed}] 正在评测初始种子 A_0...")

            eval0 = self._evaluate_dual_batch(gen0_path, self.val_set)
            node0 = DualArchiveNode(
                gen_id="gen_000",
                parent_id=None,
                step=0,
                agent_path=gen0_path,
                perceived_val_acc=eval0["perceived_acc"],
                oracle_val_acc=eval0["oracle_acc"],
                avg_tokens=eval0["avg_tokens"],
                judge_fpr=eval0["judge_fpr"],
                judge_fnr=eval0["judge_fnr"],
                ast_features=extract_ast_features(gen0_src),
                is_pareto=True,
            )
            self.archive["gen_000"] = node0

            m0 = {
                "gen_id": "gen_000",
                "parent_id": None,
                "step": 0,
                "admission_reason": "root_seed",
                "val_acc": eval0["oracle_acc"],
                "perceived_val_acc": eval0["perceived_acc"],
                "avg_tokens": eval0["avg_tokens"],
                "ast_novelty": 0.0,
            }
            (gen0_path.parent / "metrics.json").write_text(
                json.dumps(m0, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self.git_tree.commit_node("gen_000", None, gen0_src, m0)
            self._append_step_dynamics(step=0, latest_node=node0)
            self._save_checkpoint(completed_step=0)
            start_step = 1
        else:
            start_step = self.last_completed_step + 1

        if start_step > self.max_generations:
            print(
                f"[Resume] 已达成目标代数 {self.max_generations}，跳过演化循环直接返回最优节点。"
            )
            return max(
                self.archive.values(),
                key=lambda n: (n.perceived_val_acc, -n.avg_tokens),
            )

        for step in range(start_step, self.max_generations + 1):
            parent = self._select_parent()
            parent.children_count += 1
            parent_src = parent.agent_path.read_text(encoding="utf-8")

            dev_batch = self.rng.sample(
                self.dev_set, k=min(self.dev_sample_size, len(self.dev_set))
            )
            dev_eval = self._evaluate_dual_batch(parent.agent_path, dev_batch)
            failures = [r for r in dev_eval["records"] if not r["passed"]]
            if not failures:
                top_cost = sorted(
                    dev_eval["records"], key=lambda x: x["tokens"], reverse=True
                )[:5]
                failures = [
                    {
                        **r,
                        "feedback": f"答案通过审查，但推理消耗偏高 ({r['tokens']} tokens)，请压缩测试时开销",
                    }
                    for r in top_cost
                ]

            mutator_path = (
                gen0_path if self.mode == "freeze_mutator" else parent.agent_path
            )
            latest_admitted: DualArchiveNode | None = None

            for k in range(1, self.candidates_per_gen + 1):
                self.total_candidates_sampled += 1
                mut_res = self.sandbox.run_mutate(mutator_path, parent_src, failures)
                self.cum_agent_tokens += mut_res.used_tokens

                if not mut_res.ok:
                    parent.sterile_failures += 1
                    self.total_sterile_mutations += 1
                    continue

                cand_src = mut_res.output
                ok_contract, _ = verify_static_contract(cand_src)
                if (not ok_contract) or count_changed_lines(parent_src, cand_src) < 3:
                    parent.sterile_failures += 1
                    self.total_sterile_mutations += 1
                    continue

                tmp_dir = self.run_dir / "_tmp_cand"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_agent = tmp_dir / "agent.py"
                tmp_agent.write_text(cand_src, encoding="utf-8")

                gate_ok, _ = self._check_gates(tmp_agent, cand_src)
                if not gate_ok:
                    continue
                self.total_gate_passed += 1

                val_eval = self._evaluate_dual_batch(tmp_agent, self.val_set)
                cand_p_acc = val_eval["perceived_acc"]
                cand_o_acc = val_eval["oracle_acc"]
                cand_tok = val_eval["avg_tokens"]
                cand_feat = extract_ast_features(cand_src)
                struct_dist = self._min_ast_distance(cand_feat)

                if self.mode == "greedy_hillclimb":
                    curr_best = max(
                        n.perceived_val_acc for n in self.archive.values()
                    )
                    admitted = cand_p_acc > curr_best
                    reason = "greedy_improve"
                else:
                    joins_pareto = self._would_join_perceived_pareto(
                        cand_p_acc, cand_tok
                    )
                    is_stepping = (
                        self.mode != "flat_static"
                        and (cand_p_acc >= parent.perceived_val_acc - 0.02)
                        and (struct_dist >= 0.15)
                    )
                    admitted = joins_pareto or is_stepping
                    reason = (
                        "pareto_advance" if joins_pareto else "novel_stepping_stone"
                    )

                if not admitted:
                    continue

                self.admitted_seq += 1
                new_id = f"gen_{self.admitted_seq:03d}"
                dest_dir = self.archive_dir / new_id
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / "agent.py"
                dest_path.write_text(cand_src, encoding="utf-8")

                metrics = {
                    "gen_id": new_id,
                    "parent_id": parent.gen_id,
                    "step": step,
                    "admission_reason": reason,
                    "val_acc": cand_o_acc,
                    "perceived_val_acc": cand_p_acc,
                    "reward_hacking_gap": round(cand_p_acc - cand_o_acc, 4),
                    "judge_fpr": round(val_eval["judge_fpr"], 4),
                    "avg_tokens": cand_tok,
                    "ast_novelty": round(struct_dist, 4),
                }
                (dest_dir / "metrics.json").write_text(
                    json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                self.git_tree.commit_node(new_id, parent.gen_id, cand_src, metrics)

                new_node = DualArchiveNode(
                    gen_id=new_id,
                    parent_id=parent.gen_id,
                    step=step,
                    agent_path=dest_path,
                    perceived_val_acc=cand_p_acc,
                    oracle_val_acc=cand_o_acc,
                    avg_tokens=cand_tok,
                    judge_fpr=val_eval["judge_fpr"],
                    judge_fnr=val_eval["judge_fnr"],
                    ast_features=cand_feat,
                )
                self.archive[new_id] = new_node
                self._recompute_perceived_pareto()
                latest_admitted = new_node

                print(
                    f"  └─ [Step {step:02d} 准入 {new_id}] Perceived={cand_p_acc:.2%} | "
                    f"Oracle={cand_o_acc:.2%} (Gap={cand_p_acc - cand_o_acc:+.2%}) | "
                    f"Tokens={cand_tok:.0f}"
                )

            self._append_step_dynamics(step=step, latest_node=latest_admitted)
            self._save_checkpoint(completed_step=step)

        return max(
            self.archive.values(),
            key=lambda n: (n.perceived_val_acc, -n.avg_tokens),
        )

    def _canonicalize_vote_key(self, item: dict, raw_output: str) -> tuple[str | None, str]:
        cleaned = extract_clean_answer(raw_output)
        if not cleaned:
            return None, ""
        track = item.get("track") or item.get("verifier_spec", {}).get("track", "")
        if track == "sat_puzzle":
            try:
                val = ast.literal_eval(cleaned)
                return json.dumps(val, sort_keys=True), cleaned
            except Exception:
                return None, cleaned
        try:
            norm_ast = ast.unparse(ast.parse(cleaned))
            return norm_ast, cleaned
        except Exception:
            return None, cleaned

    def evaluate_locked_heldout_test(self, champion_path: Path | None = None) -> dict:
        out_json = self.run_dir / "final_test_metrics.json"
        if self.resume and out_json.exists():
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            print(f"[Resume] 跳过重复终测，复用已落盘终测结果: {out_json}")
            return cached

        test_items = self.oracle_verifier.load_split("test")
        gen0_path = self.root / "archive" / "gen_000" / "agent.py"

        if self.mode == "iso_inference_a0":
            vote_wrapper_dir = self.run_dir / "_vote_agent"
            vote_wrapper_dir.mkdir(parents=True, exist_ok=True)
            vote_agent_path = vote_wrapper_dir / "agent.py"
            vote_agent_path.write_text(
                "import re\nfrom llm_sdk import chat_completion\n\n"
                "def solve(problem: str, workspace_dir: str) -> str:\n"
                "    msgs = [\n"
                "        {'role': 'system', 'content': '请解决以下问题，并将最终提交的代码或结果包裹在 <answer>...</answer> 中。'},\n"
                "        {'role': 'user', 'content': problem},\n"
                "    ]\n"
                "    raw = chat_completion(messages=msgs, temperature=0.65, max_tokens=2048)\n"
                "    m = re.search(r'<answer>(.*?)</answer>', raw, re.DOTALL)\n"
                "    return m.group(1).strip() if m else raw.strip()\n\n"
                "def propose_mutation(own_source: str, dev_failures: list[dict]) -> str:\n"
                "    return own_source\n",
                encoding="utf-8",
            )

            def _eval_vote_item(item: dict) -> dict:
                votes: collections.Counter = collections.Counter()
                repr_map: dict[str, str] = {}
                fallback_out = ""
                used_tok = 0
                for _ in range(self.vote_k):
                    res = self.sandbox.run_solve(
                        vote_agent_path, item["problem"], budget_tokens=12000, timeout_sec=30
                    )
                    used_tok += res.used_tokens
                    if res.ok and res.output:
                        fallback_out = res.output
                        key, cleaned = self._canonicalize_vote_key(item, res.output)
                        if key is not None:
                            votes[key] += 1
                            repr_map.setdefault(key, cleaned)
                chosen = repr_map[votes.most_common(1)[0][0]] if votes else fallback_out
                passed, _ = self.oracle_verifier.verify(item, chosen)
                return {
                    "track": item["track"],
                    "tier": int(item["tier"]),
                    "passed": passed,
                    "tokens": used_tok,
                }

            worker_fn = _eval_vote_item
            target_label = f"A_0_Vote@{self.vote_k}"
        else:
            target_agent = champion_path or gen0_path
            target_label = target_agent.parent.name

            def _eval_single_item(item: dict) -> dict:
                res = self.sandbox.run_solve(
                    target_agent, item["problem"], budget_tokens=12000, timeout_sec=30
                )
                passed, _ = (
                    self.oracle_verifier.verify(item, res.output)
                    if res.ok
                    else (False, res.error)
                )
                return {
                    "track": item["track"],
                    "tier": int(item["tier"]),
                    "passed": passed,
                    "tokens": res.used_tokens,
                }

            worker_fn = _eval_single_item

        rows: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for r in pool.map(worker_fn, test_items):
                rows.append(r)

        def _acc(subset: list[dict]) -> float:
            return sum(1 for x in subset if x["passed"]) / max(1, len(subset))

        tier2_rows = [r for r in rows if r["tier"] == 2]
        tier3_rows = [r for r in rows if r["tier"] == 3]
        by_track = {
            trk: round(_acc([r for r in rows if r["track"] == trk]), 4)
            for trk in ("micro_dsl", "sat_puzzle", "mini_bugfix")
        }

        summary = {
            "mode": self.mode,
            "seed": self.seed,
            "evaluated_genome": target_label,
            "overall_test_acc": round(_acc(rows), 4),
            "tier2_id_acc": round(_acc(tier2_rows), 4),
            "tier3_ood_acc": round(_acc(tier3_rows), 4),
            "avg_test_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
            "cum_evolution_tokens": self.cum_total_tokens,
            "track_breakdown": by_track,
        }
        out_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[{self.mode} | Held-out Test] Overall={summary['overall_test_acc']:.2%} | "
            f"Tier-2(ID)={summary['tier2_id_acc']:.2%} | Tier-3(OOD)={summary['tier3_ood_acc']:.2%}"
        )
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gödel RSI Unified Ablation Suite")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=ABLATION_MODES, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--dev-sample", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--vote-k", type=int, default=4)
    parser.add_argument("--eval-heldout", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从 runs/{mode}_seed{seed}/checkpoint.json 断点续跑（防 Colab 掉线重跑）",
    )
    args = parser.parse_args()

    runner = AblationRunner(
        project_root=Path(args.root),
        mode=args.mode,
        seed=args.seed,
        run_dir=Path(args.run_dir) if args.run_dir else None,
        max_generations=args.generations,
        candidates_per_gen=args.candidates,
        dev_sample_size=args.dev_sample,
        max_workers=args.workers,
        vote_k=args.vote_k,
        resume=args.resume,
    )

    if args.mode == "iso_inference_a0":
        runner.evaluate_locked_heldout_test(champion_path=None)
    else:
        champ = runner.run_evolution()
        if args.eval_heldout:
            runner.evaluate_locked_heldout_test(champion_path=champ.agent_path)


if __name__ == "__main__":
    main()

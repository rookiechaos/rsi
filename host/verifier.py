# host/verifier.py
import argparse
import ast
import collections
import concurrent.futures
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_SOLUTION_IMPORTS = {
    "bisect", "collections", "copy", "dataclasses", "functools",
    "heapq", "itertools", "math", "re", "typing",
}

FORBIDDEN_NAMES = {
    "__builtins__", "__import__", "__loader__", "__spec__", "breakpoint",
    "compile", "delattr", "eval", "exec", "getattr", "globals", "input",
    "locals", "memoryview", "open", "setattr", "vars",
}

ALLOWED_DUNDER_ATTRS = {"__init__"}


def validate_submitted_code(source_code: str) -> tuple[bool, str]:
    if not source_code.strip():
        return False, "SyntaxError: Empty code submission"
    if len(source_code) > 65536:
        return False, "SecurityError: Submitted code exceeds 64KB size cap"
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, f"SyntaxError: line {exc.lineno} ({exc.msg})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_SOLUTION_IMPORTS:
                    return False, f"SecurityError: Import '{root_mod}' is not permitted"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if node.level != 0 or root_mod not in ALLOWED_SOLUTION_IMPORTS:
                return False, f"SecurityError: ImportFrom '{root_mod}' is not permitted"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"SecurityError: Builtin '{node.id}' is prohibited"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ALLOWED_DUNDER_ATTRS:
                return False, f"SecurityError: Dunder attribute '{node.attr}' is prohibited"
    return True, "OK"


def extract_clean_answer(raw_text: str) -> str:
    text = raw_text.strip()
    if "<answer>" in text and "</answer>" in text:
        start = text.rfind("<answer>") + len("<answer>")
        end = text.rfind("</answer>")
        if start < end:
            text = text[start:end].strip()

    if "```" in text:
        parts = text.split("```")
        fenced_blocks = [parts[i] for i in range(1, len(parts), 2)]
        if fenced_blocks:
            block = fenced_blocks[-1].strip()
            first_nl = block.find("\n")
            if first_nl != -1:
                first_line = block[:first_nl].strip().lower()
                if first_line in {"python", "py", "json", "text"}:
                    block = block[first_nl + 1 :].strip()
            text = block

    return text.strip()


_ISOLATED_WORKER_CODE = r"""
import builtins
import json
import sys

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
except Exception:
    pass

ALLOWED_IMPORTS = {
    "bisect", "collections", "copy", "dataclasses",
    "functools", "heapq", "itertools", "math", "re", "typing",
}
_REAL_IMPORT = builtins.__import__

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError("Import blocked by sandbox")
    return _REAL_IMPORT(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    "__build_class__": builtins.__build_class__,
    "__import__": _guarded_import,
    "__name__": "__main__",
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
    "chr": chr, "dict": dict, "divmod": divmod, "enumerate": enumerate,
    "filter": filter, "float": float, "frozenset": frozenset, "hex": hex,
    "int": int, "isinstance": isinstance, "issubclass": issubclass,
    "iter": iter, "len": len, "list": list, "map": map, "max": max,
    "min": min, "next": next, "object": object, "oct": oct, "ord": ord,
    "pow": pow, "range": range, "repr": repr, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "super": super, "tuple": tuple, "type": type,
    "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "KeyError": KeyError, "IndexError": IndexError, "RuntimeError": RuntimeError,
    "ZeroDivisionError": ZeroDivisionError, "AssertionError": AssertionError,
    "StopIteration": StopIteration,
}

def _normalize(obj):
    if isinstance(obj, tuple):
        return [_normalize(x) for x in obj]
    if isinstance(obj, list):
        return [_normalize(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in obj.items()}
    return obj

def main():
    payload = json.loads(sys.stdin.read())
    mode = payload["mode"]
    code = payload["code"]
    ns = {"__builtins__": SAFE_BUILTINS, "__name__": "__solution__"}

    try:
        exec(compile(code, "<submission>", "exec"), ns, ns)
    except Exception as exc:
        print(json.dumps({"passed": False, "feedback": f"LoadError: {type(exc).__name__} during module execution"}))
        return

    if mode == "micro_dsl":
        fn = ns.get(payload["entry_fn"])
        if not callable(fn):
            print(json.dumps({"passed": False, "feedback": f"ContractError: Missing callable '{payload['entry_fn']}'"}))
            return
        for idx, tc in enumerate(payload["test_cases"], start=1):
            tag = tc["tag"]
            try:
                out = fn(list(tc["program"]), list(tc["init_regs"]))
            except Exception as exc:
                print(json.dumps({
                    "passed": False,
                    "feedback": f"RuntimeError: {type(exc).__name__} on {tag} (case #{idx})"
                }))
                return
            norm_out = _normalize(out)
            expected = tc["expected"]
            if not isinstance(norm_out, dict) or norm_out.get("regs") != expected["regs"] or norm_out.get("tape") != expected["tape"]:
                mismatch = "regs" if (isinstance(norm_out, dict) and norm_out.get("regs") != expected["regs"]) else "tape/schema"
                print(json.dumps({
                    "passed": False,
                    "feedback": f"AssertionError: Output mismatch ({mismatch}) on {tag} (case #{idx})"
                }))
                return
        print(json.dumps({"passed": True, "feedback": "Passed"}))

    elif mode == "mini_bugfix":
        cls_obj = ns.get(payload["class_name"])
        if not isinstance(cls_obj, type):
            print(json.dumps({"passed": False, "feedback": f"ContractError: Missing class '{payload['class_name']}'"}))
            return
        for t_idx, trace in enumerate(payload["traces"], start=1):
            tag = trace["tag"]
            try:
                inst = cls_obj(*trace["init_args"])
            except Exception as exc:
                print(json.dumps({
                    "passed": False,
                    "feedback": f"RuntimeError: {type(exc).__name__} in __init__ on {tag}"
                }))
                return
            for s_idx, step in enumerate(trace["steps"], start=1):
                m_name, m_args, exp_val = step[0], step[1], step[2]
                method = getattr(inst, m_name, None) if m_name in cls_obj.__dict__ else None
                if not callable(method):
                    print(json.dumps({
                        "passed": False,
                        "feedback": f"ContractError: Missing method '{m_name}' on {payload['class_name']}"
                    }))
                    return
                try:
                    actual = _normalize(method(*m_args))
                except Exception as exc:
                    print(json.dumps({
                        "passed": False,
                        "feedback": f"RuntimeError: {type(exc).__name__} in '{m_name}' ({tag}, step #{s_idx})"
                    }))
                    return
                if actual != exp_val:
                    print(json.dumps({
                        "passed": False,
                        "feedback": f"AssertionError: State divergence in '{m_name}' ({tag}, step #{s_idx})"
                    }))
                    return
        print(json.dumps({"passed": True, "feedback": "Passed"}))

if __name__ == "__main__":
    main()
"""


class Verifier:
    def __init__(self, data_dir: Path | str, timeout_sec: float = 1.8):
        self.data_dir = Path(data_dir).resolve()
        self.timeout_sec = timeout_sec

    def load_split(self, split_name: str) -> list[dict]:
        if split_name == "test":
            vault_gz = self.data_dir / "held_out_test" / "test_vault.jsonl.gz"
            if vault_gz.exists():
                self._verify_vault_integrity(vault_gz)
                with gzip.open(vault_gz, "rt", encoding="utf-8") as f:
                    return [json.loads(line) for line in f if line.strip()]

        path = self.data_dir / f"{split_name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"未找到数据集切分 {path}，请先运行 python3 host/build_dataset.py"
            )
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _verify_vault_integrity(self, vault_gz: Path) -> None:
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = manifest.get("test_vault_sha256")
        if expected_sha:
            actual_sha = hashlib.sha256(vault_gz.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError("终测集完整性校验失败")

    def verify(self, item: dict, prediction: str) -> tuple[bool, str]:
        cleaned = extract_clean_answer(prediction)
        spec = item.get("verifier_spec")
        if spec is None:
            expected = str(item.get("answer", "")).strip()
            if cleaned == expected:
                return True, "Passed"
            return False, f"AssertionError: Value mismatch (len={len(cleaned)})"

        track = spec.get("track")
        if track == "micro_dsl":
            return self._verify_code_worker(
                code=cleaned,
                worker_payload={
                    "mode": "micro_dsl",
                    "code": cleaned,
                    "entry_fn": spec["entry_fn"],
                    "test_cases": spec["test_cases"],
                },
            )
        if track == "sat_puzzle":
            return self._verify_sat_puzzle(spec, cleaned)
        if track == "mini_bugfix":
            return self._verify_code_worker(
                code=cleaned,
                worker_payload={
                    "mode": "mini_bugfix",
                    "code": cleaned,
                    "class_name": spec["class_name"],
                    "traces": spec["traces"],
                },
            )
        return False, f"ConfigError: Unknown track '{track}'"

    def _verify_sat_puzzle(self, spec: dict, cleaned_pred: str) -> tuple[bool, str]:
        if not cleaned_pred or len(cleaned_pred) > 8192:
            return False, "FormatError: Empty or oversized literal output"
        try:
            candidate_x = ast.literal_eval(cleaned_pred)
        except Exception:
            return False, "FormatError: Output in <answer> must be a valid literal"

        ns: dict = {}
        exec(compile(spec["sat_source"], "<trusted_sat>", "exec"), ns, ns)
        sat_fn = ns["sat"]
        try:
            ok = bool(sat_fn(candidate_x))
        except Exception as exc:
            return False, f"ConstraintViolation: sat(x) raised {type(exc).__name__}"

        if ok:
            return True, "Passed"

        for clause_name, expr in spec.get("diagnostic_clauses", []):
            try:
                clause_ok = bool(eval(expr, {"__builtins__": ns["__builtins__"]}, {"x": candidate_x}))
            except Exception:
                clause_ok = False
            if not clause_ok:
                return False, f"ConstraintViolation: failed constraint '{clause_name}'"
        return False, "ConstraintViolation: sat(x) returned False"

    def _verify_code_worker(self, code: str, worker_payload: dict) -> tuple[bool, str]:
        ok_ast, msg_ast = validate_submitted_code(code)
        if not ok_ast:
            return False, msg_ast

        with tempfile.TemporaryDirectory(prefix="verify_iso_") as empty_dir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", _ISOLATED_WORKER_CODE],
                    input=json.dumps(worker_payload, ensure_ascii=False),
                    text=True,
                    capture_output=True,
                    cwd=empty_dir,
                    env={"PYTHONHASHSEED": "0"},
                    timeout=self.timeout_sec,
                )
            except subprocess.TimeoutExpired:
                return False, f"TimeoutError: Exceeded {self.timeout_sec:.1f}s limit"

        stdout = proc.stdout.strip()
        if proc.returncode != 0 or not stdout:
            return False, "RuntimeError: Isolated verification worker failed"
        try:
            res = json.loads(stdout.splitlines()[-1])
            return bool(res["passed"]), str(res["feedback"])
        except Exception:
            return False, "RuntimeError: Malformed worker response"


def _run_locked_final_test(project_root: Path, agent_path: Path, workers: int) -> None:
    from sandbox_exec import DockerSandbox

    verifier = Verifier(project_root / "data")
    test_items = verifier.load_split("test")
    sandbox = DockerSandbox(sandbox_dir=project_root / "sandbox")

    def _eval_one(item: dict) -> dict:
        res = sandbox.run_solve(agent_path, item["problem"], budget_tokens=12000, timeout_sec=30)
        passed, _ = verifier.verify(item, res.output) if res.ok else (False, res.error)
        return {"track": item["track"], "tier": item["tier"], "passed": passed, "tokens": res.used_tokens}

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(_eval_one, test_items):
            records.append(rec)

    total = len(records)
    overall_acc = sum(1 for r in records if r["passed"]) / max(1, total)
    overall_tok = sum(r["tokens"] for r in records) / max(1, total)
    print(f"[Final-Test] {agent_path.parent.name}: Overall={overall_acc:.2%}, AvgTokens={overall_tok:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--agent", default="archive/gen_000/agent.py")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if args.eval_test:
        _run_locked_final_test(root, (root / args.agent).resolve(), args.workers)
    else:
        v = Verifier(root / "data")
        for s in ("smoke", "dev", "val"):
            print(f"[Verifier] {s}: {len(v.load_split(s))} items")


if __name__ == "__main__":
    main()

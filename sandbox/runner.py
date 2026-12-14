# sandbox/runner.py —— 沙盒执行入口（兼容 Docker /app 与降权相对工作目录）
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path


def main() -> None:
    proto_fd = os.dup(1)
    os.set_inheritable(proto_fd, False)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", closefd=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["solve", "mutate"], required=True)
    args = parser.parse_args()

    result: dict
    try:
        payload = json.loads(sys.stdin.read())
        app_dir = Path(__file__).resolve().parent
        ws_root = app_dir / "tmp_ws" if (app_dir / "tmp_ws").exists() else Path("/tmp")

        sys.path.insert(0, str(app_dir))
        spec = importlib.util.spec_from_file_location("agent", str(app_dir / "agent.py"))
        if spec is None or spec.loader is None:
            raise RuntimeError("Failed to load agent.py")
        agent_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent_mod)

        if args.mode == "solve":
            ws_dir = tempfile.mkdtemp(prefix="ws_", dir=str(ws_root))
            output = agent_mod.solve(payload["problem"], ws_dir)
            if not isinstance(output, str):
                raise TypeError(f"solve() must return str, got {type(output).__name__}")
            result = {"ok": True, "output": output}
        else:
            output = agent_mod.propose_mutation(
                payload["own_source"], payload["dev_failures"]
            )
            if not isinstance(output, str):
                raise TypeError(
                    f"propose_mutation() must return str, got {type(output).__name__}"
                )
            result = {"ok": True, "output": output}

    except Exception as exc:
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=6),
        }

    proto_out.write(json.dumps(result, ensure_ascii=False))
    proto_out.flush()
    proto_out.close()


if __name__ == "__main__":
    main()

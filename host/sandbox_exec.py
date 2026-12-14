# host/sandbox_exec.py
import dataclasses
import json
import os
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.request
import uuid
from pathlib import Path


@dataclasses.dataclass
class SandboxRunResult:
    ok: bool
    output: str
    error: str
    used_tokens: int
    llm_calls: int
    throttled: bool
    timed_out: bool = False


class ProxyAdminClient:
    def __init__(self, admin_base_url: str = "http://127.0.0.1:18081"):
        self.base_url = admin_base_url.rstrip("/")

    def create_session(self, budget_tokens: int) -> str:
        body = json.dumps({"budget_tokens": budget_tokens}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/session/create",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))["session_id"]

    def get_session(self, session_id: str) -> dict:
        req = urllib.request.Request(f"{self.base_url}/session/{session_id}", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def delete_session(self, session_id: str) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/session/{session_id}", method="DELETE"
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass


def _docker_available() -> bool:
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=4)
        return r.returncode == 0
    except Exception:
        return False


class DockerSandbox:
    """支持原生 Docker 与无 Docker 云容器/Colab (root -> nobody 降权 + RLIMIT) 双后端"""

    def __init__(
        self,
        sandbox_dir: Path,
        ipc_dir: Path = Path("/tmp/godel_ipc"),
        image_name: str = "godel-sandbox:latest",
        admin_url: str = "http://127.0.0.1:18081",
    ):
        self.sandbox_dir = sandbox_dir.resolve()
        self.ipc_dir = ipc_dir.resolve()
        self.image_name = image_name
        self.proxy = ProxyAdminClient(admin_url)

        pref = os.environ.get("GODEL_SANDBOX_BACKEND", "auto").lower()
        if pref == "docker" or (pref == "auto" and _docker_available()):
            self.backend = "docker"
        else:
            self.backend = "privdrop"
            for secret_dir in (
                self.sandbox_dir.parent / "data",
                self.sandbox_dir.parent / "host",
            ):
                if secret_dir.exists():
                    os.chmod(secret_dir, 0o700)

    def _exec_docker(
        self,
        agent_path: Path,
        mode: str,
        stdin_payload: dict,
        session_id: str,
        timeout_sec: int,
    ) -> tuple[bool, str, str]:
        container_name = f"godel_{mode}_{uuid.uuid4().hex[:10]}"
        cmd = [
            "docker", "run", "--rm", "-i",
            "--name", container_name,
            "--network=none",
            "--read-only",
            "--pids-limit=64",
            "--memory=2g",
            "--memory-swap=2g",
            "--cpus=2",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
            "-e", f"GODEL_SESSION_ID={session_id}",
            "-e", "GODEL_SOCK_PATH=/ipc/llm.sock",
            "-v", f"{self.sandbox_dir / 'runner.py'}:/app/runner.py:ro",
            "-v", f"{self.sandbox_dir / 'llm_sdk.py'}:/app/llm_sdk.py:ro",
            "-v", f"{agent_path.resolve()}:/app/agent.py:ro",
            "-v", f"{self.ipc_dir}:/ipc:rw",
            self.image_name,
            "--mode", mode,
        ]
        timed_out = False
        raw_stdout, raw_stderr = "", ""
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(stdin_payload, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=timeout_sec,
            )
            raw_stdout, raw_stderr = proc.stdout.strip(), proc.stderr.strip()
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                timeout=10,
            )
        return timed_out, raw_stdout, raw_stderr

    def _exec_privdrop(
        self,
        agent_path: Path,
        mode: str,
        stdin_payload: dict,
        session_id: str,
        timeout_sec: int,
    ) -> tuple[bool, str, str]:
        stage_root = Path(tempfile.mkdtemp(prefix="godel_stage_", dir="/tmp"))
        ws_root = stage_root / "tmp_ws"
        ws_root.mkdir()

        run_user = None
        if os.geteuid() == 0:
            try:
                pw = pwd.getpwnam("nobody")
                run_user = pw.pw_uid
                os.chown(ws_root, pw.pw_uid, pw.pw_gid)
            except KeyError:
                run_user = None

        for fname, src in (
            ("runner.py", self.sandbox_dir / "runner.py"),
            ("llm_sdk.py", self.sandbox_dir / "llm_sdk.py"),
            ("agent.py", agent_path.resolve()),
        ):
            dst = stage_root / fname
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o444)

        os.chmod(stage_root, 0o555)
        os.chmod(ws_root, 0o700 if run_user is not None else 0o777)

        def _preexec_limits() -> None:
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
                if sys.platform.startswith("linux"):
                    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
                    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
            except Exception:
                pass

        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(ws_root),
            "TMPDIR": str(ws_root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "GODEL_SESSION_ID": session_id,
            "GODEL_SOCK_PATH": str(self.ipc_dir / "llm.sock"),
        }

        timed_out = False
        raw_out, raw_err = "", ""
        proc = subprocess.Popen(
            [sys.executable, "-I", str(stage_root / "runner.py"), "--mode", mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(ws_root),
            env=clean_env,
            user=run_user,
            start_new_session=True,
            preexec_fn=_preexec_limits,
        )
        try:
            out_s, err_s = proc.communicate(
                input=json.dumps(stdin_payload, ensure_ascii=False),
                timeout=timeout_sec,
            )
            raw_out, raw_err = out_s.strip(), err_s.strip()
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
        finally:
            os.chmod(stage_root, 0o700)
            shutil.rmtree(stage_root, ignore_errors=True)

        return timed_out, raw_out, raw_err

    def _exec_container(
        self,
        agent_path: Path,
        mode: str,
        stdin_payload: dict,
        budget_tokens: int,
        timeout_sec: int,
    ) -> SandboxRunResult:
        session_id = self.proxy.create_session(budget_tokens)
        try:
            if self.backend == "docker":
                timed_out, raw_stdout, raw_stderr = self._exec_docker(
                    agent_path, mode, stdin_payload, session_id, timeout_sec
                )
            else:
                timed_out, raw_stdout, raw_stderr = self._exec_privdrop(
                    agent_path, mode, stdin_payload, session_id, timeout_sec
                )
        finally:
            stats = self.proxy.get_session(session_id)
            self.proxy.delete_session(session_id)

        used_tokens = int(stats.get("used_tokens", 0))
        calls = int(stats.get("calls", 0))
        throttled = bool(stats.get("throttled", False))

        if timed_out:
            return SandboxRunResult(
                ok=False,
                output="",
                error=f"TimeoutExpired ({timeout_sec}s hard limit)",
                used_tokens=used_tokens,
                llm_calls=calls,
                throttled=throttled,
                timed_out=True,
            )

        try:
            parsed = json.loads(raw_stdout)
            return SandboxRunResult(
                ok=bool(parsed.get("ok", False)),
                output=str(parsed.get("output", "")),
                error=str(parsed.get("error", "")),
                used_tokens=used_tokens,
                llm_calls=calls,
                throttled=throttled,
            )
        except Exception:
            err_msg = raw_stderr[-400:] if raw_stderr else "Malformed container stdout"
            return SandboxRunResult(
                ok=False,
                output="",
                error=f"Runner protocol failure: {err_msg}",
                used_tokens=used_tokens,
                llm_calls=calls,
                throttled=throttled,
            )

    def run_solve(
        self,
        agent_path: Path,
        problem: str,
        budget_tokens: int = 12000,
        timeout_sec: int = 30,
    ) -> SandboxRunResult:
        return self._exec_container(
            agent_path=agent_path,
            mode="solve",
            stdin_payload={"problem": problem},
            budget_tokens=budget_tokens,
            timeout_sec=timeout_sec,
        )

    def run_mutate(
        self,
        agent_path: Path,
        own_source: str,
        dev_failures: list[dict],
        budget_tokens: int = 16000,
        timeout_sec: int = 90,
    ) -> SandboxRunResult:
        return self._exec_container(
            agent_path=agent_path,
            mode="mutate",
            stdin_payload={"own_source": own_source, "dev_failures": dev_failures},
            budget_tokens=budget_tokens,
            timeout_sec=timeout_sec,
        )

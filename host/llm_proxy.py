# host/llm_proxy.py
import argparse
import dataclasses
import http.server
import json
import os
import random
import secrets
import socketserver
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


@dataclasses.dataclass
class SessionQuota:
    session_id: str
    budget_tokens: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reserved_tokens: int = 0
    calls: int = 0
    throttled: bool = False
    created_at: float = dataclasses.field(default_factory=time.time)

    @property
    def used_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class QuotaRegistry:
    def __init__(self, upstream_url: str, fixed_model: str, mock_mode: bool = False):
        self.upstream_url = upstream_url
        self.fixed_model = fixed_model
        self.mock_mode = mock_mode
        self._sessions: dict[str, SessionQuota] = {}
        self._lock = threading.Lock()

    def create_session(self, budget_tokens: int) -> str:
        sid = secrets.token_hex(16)
        with self._lock:
            self._sessions[sid] = SessionQuota(session_id=sid, budget_tokens=budget_tokens)
        return sid

    def get_stats(self, sid: str) -> dict | None:
        with self._lock:
            s = self._sessions.get(sid)
            if not s:
                return None
            return {
                "session_id": s.session_id,
                "budget_tokens": s.budget_tokens,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "used_tokens": s.used_tokens,
                "calls": s.calls,
                "throttled": s.throttled,
            }

    def delete_session(self, sid: str) -> bool:
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def reserve(self, sid: str, est_prompt: int, req_max_tokens: int) -> tuple[bool, int, int, str]:
        with self._lock:
            s = self._sessions.get(sid)
            if not s:
                return False, 0, 0, "Invalid or expired session_id"
            available = s.budget_tokens - s.used_tokens - s.reserved_tokens
            min_needed = est_prompt + 16
            if available < min_needed:
                s.throttled = True
                return False, 0, 0, f"Token budget exhausted (available={available})"
            effective_max = max(16, min(req_max_tokens, available - est_prompt))
            reserved = est_prompt + effective_max
            s.reserved_tokens += reserved
            return True, effective_max, reserved, ""

    def settle(self, sid: str, reserved: int, actual_prompt: int, actual_completion: int) -> None:
        with self._lock:
            s = self._sessions.get(sid)
            if not s:
                return
            s.reserved_tokens = max(0, s.reserved_tokens - reserved)
            s.prompt_tokens += actual_prompt
            s.completion_tokens += actual_completion
            if actual_prompt + actual_completion > 0:
                s.calls += 1


def _send_json(handler: http.server.BaseHTTPRequestHandler, status: int, payload: dict) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)


def _read_json(handler: http.server.BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(length) if length > 0 else b"{}"
    return json.loads(body.decode("utf-8"))


def _build_mock_completion(messages: list[dict]) -> tuple[str, int, int]:
    last_msg = messages[-1].get("content", "") if messages else ""
    est_in = max(10, len(last_msg) // 4)
    if "propose_mutation" in last_msg and "```python" in last_msg:
        parts = last_msg.split("```python")
        orig = parts[1].split("```")[0].strip() if len(parts) > 1 else ""
        nonce = random.randint(1000, 9999)
        mutated = (
            f"# [Mock-Mutation-{nonce}] Auto-generated diagnostic header\n"
            f"# Strategy: preserve contract and verify workspace pipeline\n"
            f"# Timestamp: {int(time.time())}\n"
            + orig
        )
        reply = f"已完成故障诊断，更新后的完整源码如下：\n```python\n{mutated}\n```"
    else:
        reply = "经过推理分析，最终结果如下：\n<answer>42</answer>"
    est_out = max(10, len(reply) // 4)
    return reply, est_in, est_out


def make_data_plane_handler(registry: QuotaRegistry):
    class UnixDataPlaneHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix-sandbox"

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                _send_json(self, 404, {"error": "Endpoint not allowed on sandbox socket"})
                return

            auth = self.headers.get("Authorization", "")
            sid = auth.removeprefix("Bearer ").strip()
            try:
                req_data = _read_json(self)
            except Exception as exc:
                _send_json(self, 400, {"error": f"Bad JSON: {exc}"})
                return

            messages = req_data.get("messages", [])
            req_max_tokens = int(req_data.get("max_tokens", 2048))
            temperature = float(req_data.get("temperature", 0.2))
            est_prompt = max(16, len(json.dumps(messages, ensure_ascii=False)) // 3)

            allowed, eff_max_tokens, reserved, reason = registry.reserve(
                sid, est_prompt, req_max_tokens
            )
            if not allowed:
                _send_json(self, 429, {"error": {"message": reason, "type": "budget_exceeded"}})
                return

            actual_prompt, actual_comp = 0, 0
            try:
                if registry.mock_mode:
                    content, actual_prompt, actual_comp = _build_mock_completion(messages)
                    resp_payload = {
                        "choices": [{"message": {"role": "assistant", "content": content}}],
                        "usage": {
                            "prompt_tokens": actual_prompt,
                            "completion_tokens": actual_comp,
                            "total_tokens": actual_prompt + actual_comp,
                        },
                    }
                    _send_json(self, 200, resp_payload)
                    return

                upstream_body = json.dumps(
                    {
                        "model": registry.fixed_model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": eff_max_tokens,
                        "stream": False,
                    }
                ).encode("utf-8")

                req = urllib.request.Request(
                    registry.upstream_url,
                    data=upstream_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    resp_bytes = resp.read()
                    resp_json = json.loads(resp_bytes.decode("utf-8"))

                usage = resp_json.get("usage") or {}
                actual_prompt = int(usage.get("prompt_tokens") or est_prompt)
                content_text = (
                    resp_json.get("choices", [{}])[0].get("message", {}).get("content", "")
                )
                actual_comp = int(
                    usage.get("completion_tokens") or max(1, len(content_text) // 3)
                )
                _send_json(self, 200, resp_json)

            except urllib.error.HTTPError as http_err:
                err_text = http_err.read().decode("utf-8", errors="replace")
                _send_json(self, http_err.code, {"error": f"Upstream HTTP error: {err_text}"})
            except Exception as exc:
                _send_json(self, 502, {"error": f"Upstream proxy failure: {exc}"})
            finally:
                registry.settle(sid, reserved, actual_prompt, actual_comp)

    return UnixDataPlaneHandler


def make_control_plane_handler(registry: QuotaRegistry):
    class AdminControlHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_POST(self) -> None:
            if self.path == "/session/create":
                body = _read_json(self)
                budget = int(body.get("budget_tokens", 12000))
                sid = registry.create_session(budget)
                _send_json(self, 200, {"session_id": sid, "budget_tokens": budget})
                return
            _send_json(self, 404, {"error": "Not found"})

        def do_GET(self) -> None:
            if self.path.startswith("/session/"):
                sid = self.path.removeprefix("/session/").strip()
                stats = registry.get_stats(sid)
                if stats is None:
                    _send_json(self, 404, {"error": "Session not found"})
                else:
                    _send_json(self, 200, stats)
                return
            if self.path == "/health":
                _send_json(self, 200, {"ok": True, "model": registry.fixed_model})
                return
            _send_json(self, 404, {"error": "Not found"})

        def do_DELETE(self) -> None:
            if self.path.startswith("/session/"):
                sid = self.path.removeprefix("/session/").strip()
                deleted = registry.delete_session(sid)
                _send_json(self, 200, {"deleted": deleted})
                return
            _send_json(self, 404, {"error": "Not found"})

    return AdminControlHandler


class ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class ThreadingTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Gödel RSI Mandatory Billing Proxy")
    parser.add_argument("--uds-path", default="/tmp/godel_ipc/llm.sock")
    parser.add_argument("--admin-host", default="127.0.0.1")
    parser.add_argument("--admin-port", type=int, default=18081)
    parser.add_argument("--upstream-url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--mock", action="store_true", help="启用无 GPU 本地联调模式")
    args = parser.parse_args()

    uds_file = Path(args.uds_path)
    uds_file.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(uds_file.parent, 0o755)
    if uds_file.exists():
        uds_file.unlink()

    registry = QuotaRegistry(args.upstream_url, args.model, mock_mode=args.mock)

    uds_server = ThreadingUnixServer(str(uds_file), make_data_plane_handler(registry))
    os.chmod(uds_file, 0o666)

    admin_server = ThreadingTCPServer(
        (args.admin_host, args.admin_port), make_control_plane_handler(registry)
    )

    t_uds = threading.Thread(target=uds_server.serve_forever, daemon=True)
    t_uds.start()
    print(
        f"[LLM-Proxy] 数据面 Socket: {uds_file} | 控制面: http://{args.admin_host}:{args.admin_port} "
        f"| 模型锁定: {args.model} | Mock={args.mock}"
    )
    try:
        admin_server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LLM-Proxy] Shutting down...")
    finally:
        uds_server.server_close()
        if uds_file.exists():
            uds_file.unlink()


if __name__ == "__main__":
    main()

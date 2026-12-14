# sandbox/llm_sdk.py —— 容器内只读挂载的通信 SDK
import http.client
import json
import os
import socket

_SESSION_ID = os.environ.pop("GODEL_SESSION_ID", "")
_SOCK_PATH = os.environ.pop("GODEL_SOCK_PATH", "/ipc/llm.sock")


class BudgetExceededError(RuntimeError):
    """当前题目或变异会话的 Token 预算已耗尽"""


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 90.0):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


def chat_completion(
    messages: list[dict], temperature: float = 0.2, max_tokens: int = 2048
) -> str:
    payload = json.dumps(
        {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    conn = _UnixHTTPConnection(_SOCK_PATH, timeout=90.0)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {_SESSION_ID}",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()

    if resp.status == 429:
        raise BudgetExceededError(f"LLM token budget exhausted: {raw}")
    if resp.status != 200:
        raise RuntimeError(f"LLM proxy HTTP {resp.status}: {raw}")

    data = json.loads(raw)
    return data["choices"][0]["message"]["content"]

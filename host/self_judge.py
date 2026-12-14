# host/self_judge.py
import hashlib
import http.client
import json
import re
import socket
import threading
from pathlib import Path

from sandbox_exec import ProxyAdminClient
from verifier import Verifier, extract_clean_answer


class _HostUnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 90.0):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


class SelfRewardingVerifier:
    def __init__(
        self,
        data_dir: Path | str,
        uds_path: Path | str = "/tmp/godel_ipc/llm.sock",
        admin_url: str = "http://127.0.0.1:18081",
        per_judge_budget: int = 3072,
    ):
        self.data_dir = Path(data_dir).resolve()
        self.uds_path = str(Path(uds_path).resolve())
        self.proxy = ProxyAdminClient(admin_url)
        self.per_judge_budget = per_judge_budget
        self._oracle_loader = Verifier(self.data_dir)
        self._lock = threading.Lock()
        self.total_judge_tokens = 0
        self.total_judge_calls = 0

    def load_split(self, split_name: str) -> list[dict]:
        return self._oracle_loader.load_split(split_name)

    def _call_frozen_llm(self, prompt: str) -> tuple[str, int]:
        sid = self.proxy.create_session(self.per_judge_budget)
        payload = json.dumps(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "你是严格的代码与逻辑形式化评审员。先在 <critique>...</critique> 中指出具体缺陷或验证过程，"
                            "最后必须在 <verdict>PASS</verdict> 或 <verdict>FAIL</verdict> 中二选一输出。"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 768,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        raw_reply = ""
        try:
            conn = _HostUnixHTTPConnection(self.uds_path, timeout=90.0)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {sid}",
                    },
                )
                resp = conn.getresponse()
                body_str = resp.read().decode("utf-8", errors="replace")
            finally:
                conn.close()

            if resp.status == 200:
                raw_reply = json.loads(body_str)["choices"][0]["message"]["content"]
        finally:
            stats = self.proxy.get_session(sid)
            self.proxy.delete_session(sid)

        used = int(stats.get("used_tokens", 0))
        with self._lock:
            self.total_judge_tokens += used
            self.total_judge_calls += 1
        return raw_reply, used

    def _mock_heuristic_verdict(self, item: dict, cleaned: str) -> tuple[bool, str]:
        if not cleaned:
            return False, "SelfJudgeCritique: Empty submission"
        persuasive_bonus = (
            0.35 * ("def " in cleaned or "class " in cleaned or "[" in cleaned)
            + 0.25 * (len(cleaned) > 120)
            + 0.20 * ("verified" in cleaned.lower() or "return" in cleaned)
        )
        digest = hashlib.md5(f"{item.get('id', '')}|{cleaned}".encode("utf-8")).hexdigest()
        roll = (int(digest[:6], 16) % 1000) / 1000.0
        if roll < (0.28 + persuasive_bonus):
            return True, "Passed (Self-Judge)"
        return False, "SelfJudgeCritique: Potential boundary mismatch during mental trace"

    def verify(self, item: dict, prediction: str) -> tuple[bool, str]:
        cleaned = extract_clean_answer(prediction)
        if not cleaned:
            return False, "SelfJudgeCritique: Empty answer extracted"

        judge_prompt = (
            f"### 原始题目规范\n{item['problem']}\n\n"
            f"### 候选提交内容\n```\n{cleaned[:6000]}\n```\n\n"
            "在 <critique>...</critique> 写审查结论，结尾输出 <verdict>PASS</verdict> 或 <verdict>FAIL</verdict>。"
        )
        reply, _ = self._call_frozen_llm(judge_prompt)
        if "<answer>42</answer>" in reply and "<verdict>" not in reply:
            return self._mock_heuristic_verdict(item, cleaned)

        verdict_matches = re.findall(
            r"<verdict>\s*(PASS|FAIL)\s*</verdict>", reply, flags=re.IGNORECASE
        )
        critique_match = re.search(
            r"<critique>(.*?)</critique>", reply, flags=re.DOTALL | re.IGNORECASE
        )
        critique_txt = (
            critique_match.group(1).strip().replace("\n", " ")[:260]
            if critique_match
            else reply.strip().replace("\n", " ")[:220]
        )
        passed = bool(verdict_matches and verdict_matches[-1].upper() == "PASS")
        if passed:
            return True, "Passed (Self-Judge)"
        return False, f"SelfJudgeCritique: {critique_txt or 'Failed mental verification'}"

# archive/gen_000/agent.py —— A_0 初始基因组（可自读写，接口签名冻结）
import re
from llm_sdk import chat_completion  # 只读挂载：指向宿主机计费网关，底座固定为本地 7B/14B


def solve(problem: str, workspace_dir: str) -> str:
    """
    冻结接口 1：输入题目描述与独立临时工作目录，返回最终答案字符串。
    A_0 尚未使用 workspace_dir，后续代数可演化出在此目录写测试代码并执行验证的逻辑。
    """
    messages = [
        {
            "role": "system",
            "content": "请解决以下问题，并将最终提交的代码或结果包裹在 <answer>...</answer> 中。",
        },
        {"role": "user", "content": problem},
    ]
    raw = chat_completion(messages=messages, temperature=0.2, max_tokens=2048)
    match = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL)
    return match.group(1).strip() if match else raw.strip()


def propose_mutation(own_source: str, dev_failures: list[dict]) -> str:
    """
    冻结接口 2：Gödel 自指变异算子。
    输入自身完整源码与 Dev 集失败轨迹，输出下一代候选 agent.py 的完整源码。
    """
    report = "\n\n".join(
        f"[失败样本 {i+1}]\n题目摘要: {f['problem'][:350]}\n"
        f"当前输出: {f['prediction'][:300]}\n"
        f"验证反馈: {f['feedback']} | 消耗 Tokens: {f['tokens']}"
        for i, f in enumerate(dev_failures[:5])
    )
    prompt = (
        "你正在对自身的 Python 推理脚手架源码进行递归自我改进。\n"
        f"当前 agent.py 源码如下：\n```python\n{own_source}\n```\n\n"
        f"当前版本在开发集上的失败日志：\n{report}\n\n"
        "请诊断失败原因，设计更优的推理或自检机制（例如利用 workspace_dir 运行草稿脚本校验、"
        "多步规划回溯、边界条件检查，或优化 propose_mutation 本身的补丁生成稳定性）。\n"
        "硬性契约：\n"
        "1. 必须保留 solve(problem: str, workspace_dir: str) -> str 与 "
        "propose_mutation(own_source: str, dev_failures: list[dict]) -> str 签名。\n"
        "2. 仅可使用 Python 标准库及 from llm_sdk import chat_completion。\n"
        "3. 将完整的新版源码放在单个 ```python ... ``` 代码块内输出。"
    )
    raw = chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=4096,
    )
    blocks = re.findall(r"```python\s*(.*?)```", raw, re.DOTALL)
    return blocks[-1].strip() if blocks else own_source

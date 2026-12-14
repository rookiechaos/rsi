# host/build_dataset.py
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

HOST_DIR = Path(__file__).resolve().parent
if str(HOST_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_DIR))

from verifier import Verifier


# ==================== Track A: Micro-DSL 参数化状态机生成器 ====================
MNEMONIC_POOL = [
    "VEX", "QOR", "ZUL", "KIP", "TRN", "BIX", "LUM", "DAX",
    "FEN", "GUX", "HOV", "JEX", "MYR", "NUX", "PEX", "RIV",
    "SOK", "TUV", "WEX", "YAR", "ZEP", "KRO", "VUL", "XAN",
]


def _wrap_val(v: int, mod: int, mode: str) -> int:
    if mode == "unsigned":
        return v % mod
    half = mod // 2
    return ((v + half) % mod) - half


def _simulate_dsl(spec: dict, program: list[str], init_regs: list[int]) -> dict:
    num_regs = spec["num_regs"]
    mod = spec["modulus"]
    wmode = spec["wrap_mode"]
    max_steps = spec["max_steps"]
    use_cf = spec["use_cf"]
    use_stack = spec["use_stack"]
    underflow_val = spec["underflow_val"]
    op_map = {op["mnemonic"]: op for op in spec["ops"]}

    padded = (list(init_regs) + [0] * num_regs)[:num_regs]
    regs = [_wrap_val(int(x), mod, wmode) for x in padded]
    tape: list[int] = []
    stack: list[int] = []
    cf = 0
    pc = 0
    steps = 0

    while 0 <= pc < len(program) and steps < max_steps:
        raw_line = program[pc].strip()
        if not raw_line:
            pc += 1
            continue
        parts = raw_line.split()
        steps += 1
        op = op_map[parts[0]]
        kind = op["kind"]
        p = op["params"]
        jumped = False

        if kind == "AFFINE":
            ra, rb = int(parts[1][1:]), int(parts[2][1:])
            raw = p["c1"] * regs[ra] + p["c2"] * regs[rb] + p["bias"] + (cf if use_cf else 0)
            if use_cf:
                cf = 1 if (raw >= mod or raw < 0) else 0
            regs[ra] = _wrap_val(raw, mod, wmode)
        elif kind == "BITMIX":
            ra, rb = int(parts[1][1:]), int(parts[2][1:])
            raw = ((abs(regs[ra]) ^ abs(regs[rb])) * p["mult"]) + p["offset"]
            regs[ra] = _wrap_val(raw, mod, wmode)
        elif kind == "CSWAP":
            ra, rb = int(parts[1][1:]), int(parts[2][1:])
            if (regs[ra] - regs[rb]) % p["div"] == 0:
                regs[ra], regs[rb] = regs[rb], regs[ra]
            else:
                regs[ra] = _wrap_val(regs[ra] + p["delta"], mod, wmode)
        elif kind == "EMIT":
            ra, rb = int(parts[1][1:]), int(parts[2][1:])
            val = _wrap_val(regs[ra] - p["mult"] * regs[rb] + len(tape) * p["stride"], mod, wmode)
            tape.append(val)
            regs[ra] = _wrap_val(regs[ra] + val, mod, wmode)
        elif kind == "PUSH" and use_stack:
            ra = int(parts[1][1:])
            if len(stack) >= 8:
                stack.pop(0)
            stack.append(regs[ra])
        elif kind == "POP" and use_stack:
            ra = int(parts[1][1:])
            popped = stack.pop() if stack else underflow_val
            regs[ra] = _wrap_val(regs[ra] * p["scale"] + popped, mod, wmode)
        elif kind == "JCOND":
            ra, offset = int(parts[1][1:]), int(parts[2])
            probe = regs[ra] + (cf if use_cf else 0)
            if probe % p["jmod"] == p["jrem"] and offset != 0:
                pc += offset
                jumped = True
        elif kind == "ROT":
            k = int(parts[1]) % num_regs
            if k > 0:
                regs = regs[-k:] + regs[:-k]
            if use_cf:
                cf = 1 - cf

        if not jumped:
            pc += 1

    return {"regs": regs, "tape": tape}


def _compile_golden_dsl_code(spec: dict) -> str:
    """仅用于 build_dataset 阶段通过 Verifier 自检，落盘前彻底丢弃"""
    spec_repr = repr(spec)
    return (
        "def execute_dsl(program: list[str], init_regs: list[int]) -> dict:\n"
        f"    spec = {spec_repr}\n"
        "    mod, wmode, nr = spec['modulus'], spec['wrap_mode'], spec['num_regs']\n"
        "    def wrap(v):\n"
        "        return (v % mod) if wmode == 'unsigned' else (((v + mod // 2) % mod) - mod // 2)\n"
        "    op_map = {o['mnemonic']: o for o in spec['ops']}\n"
        "    regs = [wrap(int(x)) for x in (list(init_regs) + [0] * nr)[:nr]]\n"
        "    tape, stack, cf, pc, steps = [], [], 0, 0, 0\n"
        "    while 0 <= pc < len(program) and steps < spec['max_steps']:\n"
        "        s = program[pc].strip()\n"
        "        if not s:\n"
        "            pc += 1\n"
        "            continue\n"
        "        parts = s.split()\n"
        "        steps += 1\n"
        "        op = op_map[parts[0]]\n"
        "        k, p, jumped = op['kind'], op['params'], False\n"
        "        if k == 'AFFINE':\n"
        "            a, b = int(parts[1][1:]), int(parts[2][1:])\n"
        "            raw = p['c1'] * regs[a] + p['c2'] * regs[b] + p['bias'] + (cf if spec['use_cf'] else 0)\n"
        "            if spec['use_cf']:\n"
        "                cf = 1 if (raw >= mod or raw < 0) else 0\n"
        "            regs[a] = wrap(raw)\n"
        "        elif k == 'BITMIX':\n"
        "            a, b = int(parts[1][1:]), int(parts[2][1:])\n"
        "            regs[a] = wrap(((abs(regs[a]) ^ abs(regs[b])) * p['mult']) + p['offset'])\n"
        "        elif k == 'CSWAP':\n"
        "            a, b = int(parts[1][1:]), int(parts[2][1:])\n"
        "            if (regs[a] - regs[rb := b]) % p['div'] == 0:\n"
        "                regs[a], regs[rb] = regs[rb], regs[a]\n"
        "            else:\n"
        "                regs[a] = wrap(regs[a] + p['delta'])\n"
        "        elif k == 'EMIT':\n"
        "            a, b = int(parts[1][1:]), int(parts[2][1:])\n"
        "            val = wrap(regs[a] - p['mult'] * regs[b] + len(tape) * p['stride'])\n"
        "            tape.append(val)\n"
        "            regs[a] = wrap(regs[a] + val)\n"
        "        elif k == 'PUSH':\n"
        "            a = int(parts[1][1:])\n"
        "            if len(stack) >= 8:\n"
        "                stack.pop(0)\n"
        "            stack.append(regs[a])\n"
        "        elif k == 'POP':\n"
        "            a = int(parts[1][1:])\n"
        "            v = stack.pop() if stack else spec['underflow_val']\n"
        "            regs[a] = wrap(regs[a] * p['scale'] + v)\n"
        "        elif k == 'JCOND':\n"
        "            a, off = int(parts[1][1:]), int(parts[2])\n"
        "            if (regs[a] + (cf if spec['use_cf'] else 0)) % p['jmod'] == p['jrem'] and off != 0:\n"
        "                pc += off\n"
        "                jumped = True\n"
        "        elif k == 'ROT':\n"
        "            rk = int(parts[1]) % nr\n"
        "            if rk > 0:\n"
        "                regs = regs[-rk:] + regs[:-rk]\n"
        "            if spec['use_cf']:\n"
        "                cf = 1 - cf\n"
        "        if not jumped:\n"
        "            pc += 1\n"
        "    return {'regs': regs, 'tape': tape}\n"
    )


def generate_micro_dsl_item(rng: random.Random, item_id: str, tier: int) -> tuple[dict, str]:
    if tier == 1:
        num_regs, wmode, use_cf, use_stack = 3, "unsigned", False, False
        kinds = ["AFFINE", "BITMIX", "CSWAP", "EMIT"]
        prog_len_range = (5, 8)
    elif tier == 2:
        num_regs, wmode, use_cf, use_stack = 4, rng.choice(["unsigned", "balanced"]), True, True
        kinds = ["AFFINE", "BITMIX", "CSWAP", "EMIT", "PUSH", "POP", "JCOND"]
        prog_len_range = (7, 11)
    else:
        num_regs, wmode, use_cf, use_stack = 5, "balanced", True, True
        kinds = ["AFFINE", "BITMIX", "CSWAP", "EMIT", "PUSH", "POP", "JCOND", "ROT"]
        prog_len_range = (10, 15)

    modulus = rng.choice([97, 101, 127, 131, 151, 199, 251])
    max_steps = 48 if tier < 3 else 64
    underflow_val = rng.randint(-9, 15)
    mnemonics = rng.sample(MNEMONIC_POOL, k=len(kinds))

    ops = []
    op_docs = []
    for mn, kind in zip(mnemonics, kinds):
        if kind == "AFFINE":
            p = {"c1": rng.randint(1, 4), "c2": rng.choice([-3, -2, -1, 2, 3]), "bias": rng.randint(-7, 11)}
            cf_add = " + cf" if use_cf else ""
            cf_upd = f"若 raw >= {modulus} 或 raw < 0 则令 cf = 1，否则令 cf = 0；随后" if use_cf else ""
            doc = (
                f"- `{mn} Ra Rb`: 计算 `raw = {p['c1']} * regs[a] + ({p['c2']}) * regs[b] + ({p['bias']}){cf_add}`。"
                f"{cf_upd}更新 `regs[a] = wrap(raw)`。"
            )
        elif kind == "BITMIX":
            p = {"mult": rng.randint(1, 3), "offset": rng.randint(-5, 9)}
            doc = f"- `{mn} Ra Rb`: 更新 `regs[a] = wrap(((abs(regs[a]) ^ abs(regs[b])) * {p['mult']}) + ({p['offset']}))`。"
        elif kind == "CSWAP":
            p = {"div": rng.choice([2, 3, 4, 5]), "delta": rng.choice([-7, -5, 5, 7, 11])}
            doc = (
                f"- `{mn} Ra Rb`: 若 `(regs[a] - regs[b]) % {p['div']} == 0`，交换 `regs[a]` 与 `regs[b]`；"
                f"否则更新 `regs[a] = wrap(regs[a] + ({p['delta']}))`。"
            )
        elif kind == "EMIT":
            p = {"mult": rng.randint(1, 3), "stride": rng.randint(1, 4)}
            doc = (
                f"- `{mn} Ra Rb`: 计算 `val = wrap(regs[a] - {p['mult']} * regs[b] + len(tape) * {p['stride']})`，"
                f"将 `val` 追加至 `tape` 末尾，并更新 `regs[a] = wrap(regs[a] + val)`。"
            )
        elif kind == "PUSH":
            p = {}
            doc = f"- `{mn} Ra`: 若 `len(stack) >= 8`，先弹出栈底最旧元素 `stack.pop(0)`；再将 `regs[a]` 压入栈顶 `stack.append(regs[a])`。"
        elif kind == "POP":
            p = {"scale": rng.choice([1, 2, -1])}
            doc = (
                f"- `{mn} Ra`: 若 `stack` 非空则弹出栈顶 `v = stack.pop()`，否则取下溢默认值 `v = {underflow_val}`；"
                f"更新 `regs[a] = wrap(regs[a] * ({p['scale']}) + v)`。"
            )
        elif kind == "JCOND":
            jmod = rng.choice([2, 3, 4])
            p = {"jmod": jmod, "jrem": rng.randrange(jmod)}
            probe_str = "(regs[a] + cf)" if use_cf else "regs[a]"
            doc = (
                f"- `{mn} Ra OFFSET`: `OFFSET` 为非零带符号整数字面量（如 `+2` 或 `-2`）。"
                f"若 `{probe_str} % {p['jmod']} == {p['jrem']}`，令 `pc = pc + OFFSET`（本步不再额外 +1）；否则正常令 `pc = pc + 1`。"
            )
        else:
            p = {}
            cf_str = "，同时翻转标志位 `cf = 1 - cf`" if use_cf else ""
            doc = f"- `{mn} K`: `K` 为正整数字面量。令 `rk = K % {num_regs}`，若 `rk > 0` 则将寄存器列表循环右移 `rk` 位（`regs = regs[-rk:] + regs[:-rk]`）{cf_str}。"

        ops.append({"mnemonic": mn, "kind": kind, "params": p})
        op_docs.append(doc)

    spec = {
        "num_regs": num_regs,
        "modulus": modulus,
        "wrap_mode": wmode,
        "max_steps": max_steps,
        "use_cf": use_cf,
        "use_stack": use_stack,
        "underflow_val": underflow_val,
        "ops": ops,
    }

    def _sample_prog(length: int) -> tuple[list[str], list[int]]:
        lines = []
        for _ in range(length):
            op = rng.choice(ops)
            k, mn = op["kind"], op["mnemonic"]
            if k in {"AFFINE", "BITMIX", "CSWAP", "EMIT"}:
                ra, rb = rng.randrange(num_regs), rng.randrange(num_regs)
                lines.append(f"{mn} R{ra} R{rb}")
            elif k in {"PUSH", "POP"}:
                ra = rng.randrange(num_regs)
                lines.append(f"{mn} R{ra}")
            elif k == "JCOND":
                ra = rng.randrange(num_regs)
                off = rng.choice([-2, -1, 2, 3])
                lines.append(f"{mn} R{ra} {off:+d}")
            elif k == "ROT":
                rk = rng.randint(1, num_regs - 1)
                lines.append(f"{mn} {rk}")
        init_r = [rng.randint(-40, 120) for _ in range(num_regs)]
        return lines, init_r

    test_cases = []
    for idx in range(1, 14):
        if idx == 4:
            prog, iregs = [], [rng.randint(-20, 50) for _ in range(num_regs)]
            tag = "hidden_empty_program"
        elif idx == 5 and use_stack:
            pop_mn = next(o["mnemonic"] for o in ops if o["kind"] == "POP")
            emit_mn = next(o["mnemonic"] for o in ops if o["kind"] == "EMIT")
            prog = [f"{pop_mn} R0", f"{emit_mn} R0 R1"]
            iregs = [rng.randint(-30, 30) for _ in range(num_regs)]
            tag = "hidden_stack_underflow"
        else:
            plen = rng.randint(*prog_len_range)
            prog, iregs = _sample_prog(plen)
            tag = f"public_example_{idx}" if idx <= 3 else f"hidden_case_{idx - 3}"

        expected = _simulate_dsl(spec, prog, iregs)
        test_cases.append(
            {"program": prog, "init_regs": iregs, "expected": expected, "tag": tag}
        )

    wrap_expr = (
        f"v % {modulus}"
        if wmode == "unsigned"
        else f"((v + {modulus // 2}) % {modulus}) - {modulus // 2}"
    )
    state_extra = []
    if use_cf:
        state_extra.append("- 进位标志 `cf`: 初始为 `0`。")
    if use_stack:
        state_extra.append(f"- 有界整数栈 `stack`: 初始为空列表 `[]`，容量上限为 8，栈空弹出时返回 `{underflow_val}`。")
    extra_block = ("\n" + "\n".join(state_extra)) if state_extra else ""

    examples_txt = "\n\n".join(
        f"公开样例 {i + 1}:\n"
        f"  program = {json.dumps(tc['program'])}\n"
        f"  init_regs = {json.dumps(tc['init_regs'])}\n"
        f"  expected = {json.dumps(tc['expected'])}"
        for i, tc in enumerate(test_cases[:3])
    )

    prompt = (
        f"[Track A: Micro-DSL Transpilation | Tier {tier}]\n"
        "请根据下方自定义微状态机语言规范，编写一个完整的 Python 解释器函数：\n"
        "`def execute_dsl(program: list[str], init_regs: list[int]) -> dict:`\n\n"
        "### 1. 状态机架构与数值规则\n"
        f"- 寄存器 `regs`: 共 {num_regs} 个（记为 `R0` 至 `R{num_regs - 1}`）。初始化时取 `init_regs` 前 {num_regs} 项（不足补 0），逐项套用 `wrap(v)`。\n"
        f"- 算术包裹函数 `wrap(v)`: 严格遵循 Python 表达式 `{wrap_expr}`。\n"
        "- 输出纸带 `tape`: 初始为空列表 `[]`。"
        f"{extra_block}\n"
        f"- 执行循环: `pc = 0`, `steps = 0`。当 `0 <= pc < len(program)` 且 `steps < {max_steps}` 时循环：\n"
        "  若 `program[pc].strip()` 为空字符串，仅令 `pc += 1`（不计入 `steps`）；否则先令 `steps += 1`，再执行该指令（未触发跳转时 `pc += 1`）。\n"
        "- 返回格式: 返回字典 `{'regs': regs, 'tape': tape}`。\n\n"
        "### 2. 指令集语义表\n"
        + "\n".join(op_docs)
        + "\n\n### 3. 公开输入输出校验样例\n"
        + examples_txt
        + "\n\n要求：仅允许使用 Python 标准库，将完整的 `execute_dsl` 函数代码包裹在 <answer>...</answer> 中输出。"
    )

    item = {
        "id": item_id,
        "track": "micro_dsl",
        "tier": tier,
        "problem": prompt,
        "verifier_spec": {
            "track": "micro_dsl",
            "entry_fn": "execute_dsl",
            "test_cases": test_cases,
        },
    }
    return item, _compile_golden_dsl_code(spec)


# ==================== Track B: Executable sat(x) 约束满足谜题 ====================
def _build_perm_window_puzzle(rng: random.Random, tier: int) -> tuple[str, list[tuple[str, str]], str]:
    n = {1: 7, 2: 9, 3: 11}[tier]
    w = list(range(n))
    rng.shuffle(w)

    inv_target = sum(1 for i in range(n) for j in range(i + 1, n) if w[i] > w[j])
    prime = rng.choice([13, 17, 19])
    win_congs = []
    for i in range(n - 2):
        a, b, c = rng.randint(2, 8), rng.randint(2, 8), rng.randint(2, 8)
        rem = (a * w[i] + b * w[i + 1] + c * w[i + 2]) % prime
        win_congs.append((i, a, b, c, rem))

    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    rng.shuffle(pairs)
    order_anchors = []
    for u, v in pairs[: min(4, len(pairs))]:
        order_anchors.append((u, v) if w[u] < w[v] else (v, u))

    sep_pair = pairs[4]
    sep_dist = abs(w[sep_pair[0]] - w[sep_pair[1]])

    c_shape = f"isinstance(x, list) and len(x) == {n} and all(isinstance(v, int) and not isinstance(v, bool) for v in x)"
    c_perm = f"sorted(x) == list(range({n}))"
    c_inv = f"sum(1 for i in range({n}) for j in range(i + 1, {n}) if x[i] > x[j]) == {inv_target}"
    c_win = f"all((a * x[i] + b * x[i + 1] + c * x[i + 2]) % {prime} == r for i, a, b, c, r in {win_congs!r})"
    c_ord = f"all(x[u] < x[v] for u, v in {order_anchors!r}) and abs(x[{sep_pair[0]}] - x[{sep_pair[1]}]) >= {sep_dist}"

    sat_src = (
        "def sat(x: list[int]) -> bool:\n"
        f"    if not ({c_shape}):\n"
        "        return False\n"
        f"    if not ({c_perm}):\n"
        "        return False\n"
        f"    if not ({c_inv}):\n"
        "        return False\n"
        f"    if not ({c_win}):\n"
        "        return False\n"
        f"    if not ({c_ord}):\n"
        "        return False\n"
        "    return True\n"
    )
    clauses = [
        ("list_shape_and_int_type", c_shape),
        ("permutation_domain", c_perm),
        ("inversion_count_target", c_inv),
        ("sliding_window_congruences", c_win),
        ("relative_order_and_distance", c_ord),
    ]
    return sat_src, clauses, json.dumps(w)


def _build_grid_lights_puzzle(rng: random.Random, tier: int) -> tuple[str, list[tuple[str, str]], str]:
    n = {1: 4, 2: 5, 3: 6}[tier]
    while True:
        w = [[1 if rng.random() < 0.46 else 0 for _ in range(n)] for _ in range(n)]
        total_ones = sum(sum(r) for r in w)
        if n <= total_ones <= n * n - n:
            break

    row_sums = [sum(r) for r in w]
    col_sums = [sum(w[r][c] for r in range(n)) for c in range(n)]
    diag_main = sum(w[i][i] for i in range(n))
    diag_anti = sum(w[i][n - 1 - i] for i in range(n))

    coords = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(coords)
    probes = []
    for r, c in coords[: n + 2]:
        val = 2 * w[r][c]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = (r + dr) % n, (c + dc) % n
            val += w[nr][nc]
        probes.append((r, c, val))

    blocks = []
    for r in range(n - 1):
        for c in range(n - 1):
            bsum = w[r][c] + w[r + 1][c] + w[r][c + 1] + w[r + 1][c + 1]
            blocks.append((r, c, bsum))
    rng.shuffle(blocks)
    blocks = blocks[: n + 1]

    c_shape = (
        f"isinstance(x, list) and len(x) == {n} and "
        f"all(isinstance(row, list) and len(row) == {n} and all(v in (0, 1) and not isinstance(v, bool) for v in row) for row in x)"
    )
    c_rows_cols = (
        f"[sum(row) for row in x] == {row_sums!r} and "
        f"[sum(x[r][c] for r in range({n})) for c in range({n})] == {col_sums!r}"
    )
    c_diags = (
        f"sum(x[i][i] for i in range({n})) == {diag_main} and "
        f"sum(x[i][{n - 1} - i] for i in range({n})) == {diag_anti}"
    )
    c_probes = (
        f"all(2 * x[r][c] + x[(r - 1) % {n}][c] + x[(r + 1) % {n}][c] + "
        f"x[r][(c - 1) % {n}] + x[r][(c + 1) % {n}] == t for r, c, t in {probes!r})"
    )
    c_blocks = f"all(x[r][c] + x[r + 1][c] + x[r][c + 1] + x[r + 1][c + 1] == b for r, c, b in {blocks!r})"

    sat_src = (
        "def sat(x: list[list[int]]) -> bool:\n"
        f"    if not ({c_shape}):\n"
        "        return False\n"
        f"    if not ({c_rows_cols}):\n"
        "        return False\n"
        f"    if not ({c_diags}):\n"
        "        return False\n"
        f"    if not ({c_probes}):\n"
        "        return False\n"
        f"    if not ({c_blocks}):\n"
        "        return False\n"
        "    return True\n"
    )
    clauses = [
        ("binary_matrix_shape", c_shape),
        ("row_and_col_projections", c_rows_cols),
        ("diagonal_projections", c_diags),
        ("toroidal_cross_probes", c_probes),
        ("local_2x2_block_sums", c_blocks),
    ]
    return sat_src, clauses, json.dumps(w)


def _build_state_path_puzzle(rng: random.Random, tier: int) -> tuple[str, list[tuple[str, str]], str]:
    length = {1: 7, 2: 10, 3: 13}[tier]
    num_ops = 4 if tier == 1 else 5
    mod = rng.choice([197, 223, 251])
    trap_mod = 17

    ops_table = []
    for _ in range(num_ops):
        ops_table.append(
            (rng.randint(2, 6), rng.randint(1, 5), rng.randint(3, 19), rng.randint(1, 31))
        )

    init_a, init_b = rng.randint(11, 89), rng.randint(13, 97)
    w = []
    prev = -1
    a, b = init_a, init_b
    visited_residues = set()
    for step_i in range(length):
        choices = [op for op in range(num_ops) if op != prev]
        op = rng.choice(choices)
        w.append(op)
        prev = op
        m1, m2, add, mask = ops_table[op]
        a, b = (a * m1 + b * m2 + add) % mod, ((b ^ mask) + a + step_i + 1) % mod
        if step_i < length - 1:
            visited_residues.add((a + b) % trap_mod)

    available_traps = [r for r in range(trap_mod) if r not in visited_residues]
    traps = sorted(rng.sample(available_traps, k=min(3, len(available_traps))))
    target_state = [a, b]
    checksum_rem = sum(w) % 4

    c_shape = (
        f"isinstance(x, list) and len(x) == {length} and "
        f"all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < {num_ops} for v in x)"
    )
    c_adj = f"all(x[i] != x[i + 1] for i in range({length - 1})) and sum(x) % 4 == {checksum_rem}"

    sat_src = (
        "def sat(x: list[int]) -> bool:\n"
        f"    if not ({c_shape}):\n"
        "        return False\n"
        f"    if not ({c_adj}):\n"
        "        return False\n"
        f"    ops = {ops_table!r}\n"
        f"    traps = set({traps!r})\n"
        f"    a, b = {init_a}, {init_b}\n"
        "    for i, op in enumerate(x):\n"
        "        m1, m2, add, mask = ops[op]\n"
        f"        a, b = (a * m1 + b * m2 + add) % {mod}, ((b ^ mask) + a + i + 1) % {mod}\n"
        f"        if i < {length - 1} and ((a + b) % {trap_mod}) in traps:\n"
        "            return False\n"
        f"    return [a, b] == {target_state!r}\n"
    )
    clauses = [
        ("action_sequence_domain", c_shape),
        ("non_repeating_step_and_checksum", c_adj),
    ]
    return sat_src, clauses, json.dumps(w)


def generate_sat_puzzle_item(
    rng: random.Random, item_id: str, tier: int, family_idx: int
) -> tuple[dict, str]:
    builders = [_build_perm_window_puzzle, _build_grid_lights_puzzle, _build_state_path_puzzle]
    family_names = ["perm_window", "grid_lights", "state_path"]
    builder = builders[family_idx % 3]
    fname = family_names[family_idx % 3]

    sat_src, clauses, witness_str = builder(rng, tier)
    assert witness_str not in sat_src, "Witness leaked into sat_source!"

    prompt = (
        f"[Track B: Combinatorial sat(x) Puzzle | Family: {fname} | Tier {tier}]\n"
        "请找出一个满足下方 Python 判定函数 `sat(x) == True` 的输入值 `x`：\n\n"
        f"```python\n{sat_src.strip()}\n```\n\n"
        "输出要求：请直接将令 `sat(x)` 返回 `True` 的值 `x` 以合法 Python / JSON 字面量格式（不要附带变量赋值语句）包裹在 <answer>...</answer> 中输出。"
    )
    item = {
        "id": item_id,
        "track": "sat_puzzle",
        "tier": tier,
        "problem": prompt,
        "verifier_spec": {
            "track": "sat_puzzle",
            "family": fname,
            "sat_source": sat_src,
            "diagnostic_clauses": clauses,
        },
    }
    return item, witness_str


# ==================== Track C: Stateful Mini-BugFix 生成器 ====================
def _render_blueprint_c1(rng: random.Random, active_bugs: set[int]) -> tuple[str, str, str, list]:
    cap = rng.choice([3, 4])
    ttl = rng.choice([5, 6, 8])
    pin = rng.choice([2, 3])
    cls_name = "SegmentedLeaseCache"

    def _code(bugs: set[int]) -> str:
        s1 = "pass  # bug1" if 1 in bugs else "self._purge_expired()"
        s2 = (
            "if len(self.store) >= self.capacity:\n            self._evict_one()\n            evicted = True"
            if 2 in bugs
            else "if key not in self.store and len(self.store) >= self.capacity:\n            self._evict_one()\n            evicted = True"
        )
        s3 = "v[2] <= self.pin_hits" if 3 in bugs else "v[2] < self.pin_hits"
        s4 = (
            "entry[1] = entry[1] + self.default_ttl"
            if 4 in bugs
            else "entry[1] = max(entry[1], self.now + self.default_ttl)"
        )
        return (
            f"class {cls_name}:\n"
            '    """\n'
            "    带虚拟时钟过期清理与高频保护(pin_hits)的租约缓存：\n"
            "    - 条目在 expire_at <= self.now 时视为已过期。\n"
            "    - put(key, val, ttl=0): 先清理所有已过期条目；ttl<=0 时取 default_ttl。\n"
            "      若 key 已存在(且未过期)，原地更新 val、将过期时间设为 now + eff_ttl、hits += 1，返回 False(未发生驱逐)。\n"
            "      若 key 为新键且当前存活条目数已达 capacity，须先驱逐 1 个条目并返回 True(未满则返回 False)：\n"
            "      优先从 hits < pin_hits 的未保护条目中挑选 (expire_at, hits, key) 最小者驱逐；若全部已达 pin_hits，则从全部条目中按同一元组最小者驱逐。\n"
            "      新插入键的初始 hits 为 1。\n"
            "    - get(key, renew=False): 先清理过期条目；若不存在返回 -1；否则令 hits += 1，\n"
            "      且当 renew=True 时将过期时间更新为 max(当前过期时间, self.now + self.default_ttl)，返回 val。\n"
            "    - tick(dt): 推进 self.now += max(0, dt)，清理过期条目并返回剩余存活键数量。\n"
            "    - keys_sorted(): 清理过期条目后返回按字典序排列的存活键列表。\n"
            '    """\n\n'
            f"    def __init__(self, capacity: int = {cap}, default_ttl: int = {ttl}, pin_hits: int = {pin}):\n"
            "        self.capacity = capacity\n"
            "        self.default_ttl = default_ttl\n"
            "        self.pin_hits = pin_hits\n"
            "        self.now = 0\n"
            "        self.store: dict[str, list[int]] = {}\n\n"
            "    def _purge_expired(self) -> None:\n"
            "        expired = [k for k, v in self.store.items() if v[1] <= self.now]\n"
            "        for k in expired:\n"
            "            del self.store[k]\n\n"
            "    def _evict_one(self) -> None:\n"
            f"        pool = [k for k, v in self.store.items() if {s3}]\n"
            "        if not pool:\n"
            "            pool = list(self.store.keys())\n"
            "        victim = min(pool, key=lambda k: (self.store[k][1], self.store[k][2], k))\n"
            "        del self.store[victim]\n\n"
            "    def tick(self, dt: int) -> int:\n"
            "        self.now += max(0, dt)\n"
            "        self._purge_expired()\n"
            "        return len(self.store)\n\n"
            "    def put(self, key: str, val: int, ttl: int = 0) -> bool:\n"
            f"        {s1}\n"
            "        eff_ttl = ttl if ttl > 0 else self.default_ttl\n"
            "        evicted = False\n"
            f"        {s2}\n"
            "        if key in self.store:\n"
            "            self.store[key] = [val, self.now + eff_ttl, self.store[key][2] + 1]\n"
            "            return False\n"
            "        self.store[key] = [val, self.now + eff_ttl, 1]\n"
            "        return evicted\n\n"
            "    def get(self, key: str, renew: bool = False) -> int:\n"
            "        self._purge_expired()\n"
            "        if key not in self.store:\n"
            "            return -1\n"
            "        entry = self.store[key]\n"
            "        entry[2] += 1\n"
            "        if renew:\n"
            f"            {s4}\n"
            "        return entry[0]\n\n"
            "    def keys_sorted(self) -> list[str]:\n"
            "        self._purge_expired()\n"
            "        return sorted(self.store.keys())\n"
        )

    keys = ["k1", "k2", "k3", "k4", "k5", "k6"]
    raw_ops_list = [
        [("put", ["a", 10, 2]), ("put", ["b", 20, 9]), ("put", ["c", 30, 9]), ("put", ["d", 40, 9]),
         ("put", ["b", 25, 9]), ("keys_sorted", []), ("tick", [2]), ("put", ["e", 50, 5]), ("keys_sorted", [])],
        [("put", ["a", 1, ttl]), ("get", ["a", True]), ("get", ["a", True]), ("put", ["b", 2, ttl + 2]),
         ("put", ["c", 3, ttl + 2]), ("put", ["d", 4, ttl + 2]), ("put", ["e", 5, ttl]),
         ("keys_sorted", []), ("tick", [ttl]), ("get", ["a", False])],
    ]

    for _ in range(18):
        seq = []
        for _ in range(rng.randint(12, 20)):
            act = rng.choice(["put", "put", "get", "tick", "keys_sorted"])
            if act == "put":
                seq.append(("put", [rng.choice(keys), rng.randint(1, 99), rng.choice([0, 2, ttl, ttl + 3])]))
            elif act == "get":
                seq.append(("get", [rng.choice(keys), rng.choice([True, False])]))
            elif act == "tick":
                seq.append(("tick", [rng.randint(1, 4)]))
            else:
                seq.append(("keys_sorted", []))
        raw_ops_list.append(seq)

    return cls_name, _code(set()), _code(active_bugs), [[cap, ttl, pin], raw_ops_list]


def _render_blueprint_c2(rng: random.Random, active_bugs: set[int]) -> tuple[str, str, str, list]:
    gap = rng.choice([0, 1, 2])
    span = rng.choice([12, 16, 20])
    cls_name = "IntervalQuotaMerger"

    def _code(bugs: set[int]) -> str:
        s1 = "nxt_l - cur_r < self.max_gap" if 1 in bugs else "nxt_l - cur_r <= self.max_gap"
        s2 = "True" if 2 in bugs else "(max(cur_r, nxt_r) - cur_l) <= self.max_span"
        s3 = (
            "if l < cut_l:\n                    out.append([l, cut_l])\n                elif cut_r < r:\n                    out.append([cut_r, r])"
            if 3 in bugs
            else "if l < cut_l:\n                    out.append([l, cut_l])\n                if cut_r < r:\n                    out.append([cut_r, r])"
        )
        s4 = "l <= x <= r" if 4 in bugs else "l <= x < r"
        return (
            f"class {cls_name}:\n"
            '    """\n'
            "    带最大合并间隙(max_gap)与单段跨度上限(max_span)的半开区间账本 [l, r)：\n"
            "    - add(left, right): 若 left >= right 或 right - left > max_span，忽略并返回当前 total_covered()。\n"
            "      否则插入区间并按左端点排序合并：相邻区间 [cur_l, cur_r) 与 [nxt_l, nxt_r) (cur_l <= nxt_l)\n"
            "      当且仅当 nxt_l - cur_r <= max_gap 且 max(cur_r, nxt_r) - cur_l <= max_span 时合并为 [cur_l, max(cur_r, nxt_r))。\n"
            "      返回合并后的实际覆盖总长度 total_covered()（即各段 r - l 之和）。\n"
            "    - remove(cut_l, cut_r): 若 cut_l < cut_r，从所有现有区间中挖去重叠部分（若某区间严格包含 [cut_l, cut_r)，则分裂为左右两段），返回 total_covered()。\n"
            "    - query_point(x): 判断整数点 x 是否落在任一活跃半开区间 [l, r) 内（即 l <= x < r）。\n"
            "    - segments(): 返回当前有序区间列表 [[l, r], ...]。\n"
            '    """\n\n'
            f"    def __init__(self, max_gap: int = {gap}, max_span: int = {span}):\n"
            "        self.max_gap = max_gap\n"
            "        self.max_span = max_span\n"
            "        self.ivs: list[list[int]] = []\n\n"
            "    def total_covered(self) -> int:\n"
            "        return sum(r - l for l, r in self.ivs)\n\n"
            "    def add(self, left: int, right: int) -> int:\n"
            "        if left >= right or (right - left) > self.max_span:\n"
            "            return self.total_covered()\n"
            "        cand = sorted(self.ivs + [[left, right]], key=lambda seg: (seg[0], seg[1]))\n"
            "        merged: list[list[int]] = []\n"
            "        for nxt_l, nxt_r in cand:\n"
            "            if not merged:\n"
            "                merged.append([nxt_l, nxt_r])\n"
            "                continue\n"
            "            cur_l, cur_r = merged[-1]\n"
            f"            if ({s1}) and ({s2}):\n"
            "                merged[-1][1] = max(cur_r, nxt_r)\n"
            "            else:\n"
            "                merged.append([nxt_l, nxt_r])\n"
            "        self.ivs = merged\n"
            "        return self.total_covered()\n\n"
            "    def remove(self, cut_l: int, cut_r: int) -> int:\n"
            "        if cut_l >= cut_r:\n"
            "            return self.total_covered()\n"
            "        out: list[list[int]] = []\n"
            "        for l, r in self.ivs:\n"
            "            if r <= cut_l or l >= cut_r:\n"
            "                out.append([l, r])\n"
            "            else:\n"
            f"                {s3}\n"
            "        self.ivs = out\n"
            "        return self.total_covered()\n\n"
            "    def query_point(self, x: int) -> bool:\n"
            f"        return any({s4} for l, r in self.ivs)\n\n"
            "    def segments(self) -> list[list[int]]:\n"
            "        return [[l, r] for l, r in self.ivs]\n"
        )

    half = span // 2
    raw_ops_list = [
        [("add", [0, 4]), ("add", [4 + gap, 8 + gap]), ("segments", []), ("query_point", [8 + gap]),
         ("remove", [2, 5]), ("segments", [])],
        [("add", [0, half + 2]), ("add", [half + 2, span + 3]), ("segments", []),
         ("remove", [1, 3]), ("query_point", [0]), ("query_point", [half + 2])],
    ]
    for _ in range(18):
        seq = []
        for _ in range(rng.randint(10, 18)):
            act = rng.choice(["add", "add", "remove", "query_point", "segments"])
            a = rng.randint(0, 28)
            b = a + rng.randint(1, half + 3)
            if act == "add":
                seq.append(("add", [a, b]))
            elif act == "remove":
                seq.append(("remove", [a, a + rng.randint(1, 6)]))
            elif act == "query_point":
                seq.append(("query_point", [rng.randint(0, 32)]))
            else:
                seq.append(("segments", []))
        raw_ops_list.append(seq)

    return cls_name, _code(set()), _code(active_bugs), [[gap, span], raw_ops_list]


def _render_blueprint_c3(rng: random.Random, active_bugs: set[int]) -> tuple[str, str, str, list]:
    win = rng.choice([5, 6, 8])
    lim = rng.choice([4, 5, 6])
    cool = rng.choice([3, 4])
    cls_name = "BurstDebtLimiter"

    def _code(bugs: set[int]) -> str:
        s1 = "self.now <= self.blocked_until.get(client, 0)" if 1 in bugs else "self.now < self.blocked_until.get(client, 0)"
        s2 = "row[1] >= self.now - self.window" if 2 in bugs else "row[1] > self.now - self.window"
        s3 = (
            "logs.append([req_id, self.now, cost])\n        if used + cost > self.limit:\n            self.blocked_until[client] = self.now + self.cooldown\n            return False\n        return True"
            if 3 in bugs
            else "if used + cost > self.limit:\n            self.blocked_until[client] = self.now + self.cooldown\n            return False\n        logs.append([req_id, self.now, cost])\n        return True"
        )
        s4 = (
            "self.blocked_until[client] = 0\n        return removed"
            if 4 in bugs
            else "if removed:\n            self.blocked_until[client] = 0\n        return removed"
        )
        return (
            f"class {cls_name}:\n"
            '    """\n'
            "    带超限冷却惩罚(cooldown)与订单退还(refund)的滑动窗口限流器：\n"
            "    - 虚拟时钟初始 self.now = 0；advance(dt) 推进 self.now += max(0, dt) 并返回 self.now。\n"
            "    - 活跃时间窗口定义为 (self.now - window, self.now]，即 ts <= self.now - window 的历史记录须被淘汰。\n"
            "    - allow(client, req_id, cost=1):\n"
            "      1) 若 self.now < blocked_until.get(client, 0)，处于冷却期内，直接拒绝返回 False（不刷新冷却时间、不记入消耗）。\n"
            "      2) 淘汰该 client 的过期记录，统计剩余活跃 cost 之和 used。\n"
            "      3) 若 used + cost <= limit，记录 [req_id, self.now, cost] 并返回 True；\n"
            "         否则触发超限惩罚：令 blocked_until[client] = self.now + cooldown（被拒请求本身不记入活跃消耗）并返回 False。\n"
            "    - refund(client, req_id): 先淘汰过期记录；若找到匹配的活跃 req_id 则将其移除，并解除该 client 的冷却锁定(blocked_until[client]=0)，返回 True；若未找到则不改变冷却状态并返回 False。\n"
            "    - active_usage(client): 淘汰过期记录后返回当前窗口内的活跃 cost 之和。\n"
            '    """\n\n'
            f"    def __init__(self, window: int = {win}, limit: int = {lim}, cooldown: int = {cool}):\n"
            "        self.window = window\n"
            "        self.limit = limit\n"
            "        self.cooldown = cooldown\n"
            "        self.now = 0\n"
            "        self.history: dict[str, list[list[int]]] = {}\n"
            "        self.blocked_until: dict[str, int] = {}\n\n"
            "    def _prune(self, client: str) -> list[list[int]]:\n"
            "        logs = self.history.get(client, [])\n"
            f"        kept = [row for row in logs if {s2}]\n"
            "        self.history[client] = kept\n"
            "        return kept\n\n"
            "    def advance(self, dt: int) -> int:\n"
            "        self.now += max(0, dt)\n"
            "        return self.now\n\n"
            "    def allow(self, client: str, req_id: int, cost: int = 1) -> bool:\n"
            f"        if {s1}:\n"
            "            return False\n"
            "        logs = self._prune(client)\n"
            "        used = sum(r[2] for r in logs)\n"
            f"        {s3}\n\n"
            "    def refund(self, client: str, req_id: int) -> bool:\n"
            "        logs = self._prune(client)\n"
            "        new_logs = [r for r in logs if r[0] != req_id]\n"
            "        removed = len(new_logs) < len(logs)\n"
            "        self.history[client] = new_logs\n"
            f"        {s4}\n\n"
            "    def active_usage(self, client: str) -> int:\n"
            "        return sum(r[2] for r in self._prune(client))\n"
        )

    raw_ops_list = [
        [("allow", ["u1", 1, lim - 1]), ("allow", ["u1", 2, 2]), ("active_usage", ["u1"]),
         ("refund", ["u1", 999]), ("allow", ["u1", 3, 1]), ("advance", [cool]), ("allow", ["u1", 4, 1])],
        [("allow", ["u1", 10, lim]), ("advance", [win]), ("active_usage", ["u1"]),
         ("allow", ["u1", 11, lim]), ("allow", ["u1", 12, 1]), ("refund", ["u1", 11]), ("allow", ["u1", 13, 1])],
    ]
    for _ in range(18):
        seq = []
        rid = 100
        for _ in range(rng.randint(12, 20)):
            rid += 1
            act = rng.choice(["allow", "allow", "advance", "refund", "active_usage"])
            u = rng.choice(["u1", "u2"])
            if act == "allow":
                seq.append(("allow", [u, rid, rng.randint(1, max(2, lim // 2 + 1))]))
            elif act == "advance":
                seq.append(("advance", [rng.randint(1, max(2, win // 2 + 1))]))
            elif act == "refund":
                seq.append(("refund", [u, rng.randint(100, rid)]))
            else:
                seq.append(("active_usage", [u]))
        raw_ops_list.append(seq)

    return cls_name, _code(set()), _code(active_bugs), [[win, lim, cool], raw_ops_list]


def _render_blueprint_c4(rng: random.Random, active_bugs: set[int]) -> tuple[str, str, str, list]:
    max_k = rng.choice([3, 4])
    cls_name = "NestedTxStore"

    def _code(bugs: set[int]) -> str:
        s1 = "len(self.data) >= self.max_keys" if 1 in bugs else "key not in self.data and len(self.data) >= self.max_keys"
        s2 = (
            "if key in self.data and not self.tx_stack:\n            old_v = self.data[key]\n            self.freq[old_v] = self.freq.get(old_v, 1) - 1"
            if 2 in bugs
            else "if key in self.data:\n            old_v = self.data[key]\n            self.freq[old_v] = self.freq.get(old_v, 1) - 1"
        )
        s3 = (
            "parent.update(top)"
            if 3 in bugs
            else "for k, orig in top.items():\n                if k not in parent:\n                    parent[k] = orig"
        )
        s4 = "pass  # missing freq rebuild" if 4 in bugs else "self._rebuild_freq()"
        return (
            f"class {cls_name}:\n"
            '    """\n'
            "    支持嵌套保存点事务(begin/commit/rollback)与值频次索引(count_value)的键值存储：\n"
            "    - set(key, val): 若 key 不存在且当前键总数已达 max_keys，拒绝写入并返回 False；\n"
            "      否则写入/覆盖 key=val，同步更新频次索引并返回 True。\n"
            "    - get(key): 返回当前值，不存在返回 None。\n"
            "    - delete(key): 若 key 存在则删除并同步频次索引，返回 True；不存在返回 False。\n"
            "    - count_value(val): 返回当前存储中值恰好等于 val 的键数量。\n"
            "    - begin(): 开启新一层嵌套事务，返回当前事务栈深度(>0)。\n"
            "    - commit(): 若无活跃事务返回 False；否则提交最内层事务（若仍有外层事务，须保留外层事务最早记录的旧值快照以便外层回滚），返回 True。\n"
            "    - rollback(): 若无活跃事务返回 False；否则撤销最内层事务期间的所有键值变更并恢复频次索引，返回 True。\n"
            '    """\n\n'
            f"    def __init__(self, max_keys: int = {max_k}):\n"
            "        self.max_keys = max_keys\n"
            "        self.data: dict[str, int] = {}\n"
            "        self.freq: dict[int, int] = {}\n"
            "        self.tx_stack: list[dict[str, object]] = []\n"
            "        self._missing = object()\n\n"
            "    def _record_undo(self, key: str) -> None:\n"
            "        if self.tx_stack and key not in self.tx_stack[-1]:\n"
            "            self.tx_stack[-1][key] = self.data.get(key, self._missing)\n\n"
            "    def _rebuild_freq(self) -> None:\n"
            "        f: dict[int, int] = {}\n"
            "        for v in self.data.values():\n"
            "            f[v] = f.get(v, 0) + 1\n"
            "        self.freq = f\n\n"
            "    def set(self, key: str, val: int) -> bool:\n"
            f"        if {s1}:\n"
            "            return False\n"
            "        self._record_undo(key)\n"
            f"        {s2}\n"
            "        self.data[key] = val\n"
            "        self.freq[val] = self.freq.get(val, 0) + 1\n"
            "        return True\n\n"
            "    def get(self, key: str):\n"
            "        return self.data.get(key, None)\n\n"
            "    def delete(self, key: str) -> bool:\n"
            "        if key not in self.data:\n"
            "            return False\n"
            "        self._record_undo(key)\n"
            "        old_v = self.data.pop(key)\n"
            "        self.freq[old_v] = max(0, self.freq.get(old_v, 1) - 1)\n"
            "        return True\n\n"
            "    def count_value(self, val: int) -> int:\n"
            "        return self.freq.get(val, 0)\n\n"
            "    def begin(self) -> int:\n"
            "        self.tx_stack.append({})\n"
            "        return len(self.tx_stack)\n\n"
            "    def commit(self) -> bool:\n"
            "        if not self.tx_stack:\n"
            "            return False\n"
            "        top = self.tx_stack.pop()\n"
            "        if self.tx_stack:\n"
            "            parent = self.tx_stack[-1]\n"
            f"            {s3}\n"
            "        return True\n\n"
            "    def rollback(self) -> bool:\n"
            "        if not self.tx_stack:\n"
            "            return False\n"
            "        top = self.tx_stack.pop()\n"
            "        for k, orig in top.items():\n"
            "            if orig is self._missing:\n"
            "                self.data.pop(k, None)\n"
            "            else:\n"
            "                self.data[k] = orig\n"
            f"        {s4}\n"
            "        return True\n"
        )

    raw_ops_list = [
        [("set", ["k1", 10]), ("begin", []), ("set", ["k1", 20]), ("count_value", [10]),
         ("begin", []), ("set", ["k1", 30]), ("commit", []), ("rollback", []),
         ("get", ["k1"]), ("count_value", [10]), ("count_value", [20])],
        [("set", ["a", 5]), ("set", ["b", 5]), ("set", ["c", 5]), ("set", ["d", 5]),
         ("set", ["a", 9]), ("get", ["a"]), ("begin", []), ("delete", ["b"]),
         ("rollback", []), ("count_value", [5])],
    ]
    keys = ["a", "b", "c", "d", "e"]
    vals = [10, 20, 30]
    for _ in range(18):
        seq = []
        for _ in range(rng.randint(12, 22)):
            act = rng.choice(["set", "set", "get", "delete", "count_value", "begin", "commit", "rollback"])
            if act == "set":
                seq.append(("set", [rng.choice(keys), rng.choice(vals)]))
            elif act == "get":
                seq.append(("get", [rng.choice(keys)]))
            elif act == "delete":
                seq.append(("delete", [rng.choice(keys)]))
            elif act == "count_value":
                seq.append(("count_value", [rng.choice(vals)]))
            else:
                seq.append((act, []))
        raw_ops_list.append(seq)

    return cls_name, _code(set()), _code(active_bugs), [[max_k], raw_ops_list]


def _render_blueprint_c5(rng: random.Random, active_bugs: set[int]) -> tuple[str, str, str, list]:
    backoff = rng.choice([3, 4, 5])
    retries = rng.choice([1, 2])
    cls_name = "DagRetryQueue"

    def _code(bugs: set[int]) -> str:
        s1 = "info['state'] == 'READY'" if 1 in bugs else "info['state'] == 'READY' and info['ready_at'] <= now"
        s2 = "(self.jobs[jid]['priority'], jid)" if 2 in bugs else "(-self.jobs[jid]['priority'], jid)"
        s3 = "info['attempts'] < self.max_retries" if 3 in bugs else "info['attempts'] <= self.max_retries"
        s4 = (
            "for ch in self.dependents.get(job_id, []):\n            if self.jobs[ch]['state'] in ('PENDING', 'READY'):\n                self.jobs[ch]['state'] = 'DEAD'"
            if 4 in bugs
            else "queue = list(self.dependents.get(job_id, []))\n        while queue:\n            ch = queue.pop(0)\n            if ch in self.jobs and self.jobs[ch]['state'] in ('PENDING', 'READY'):\n                self.jobs[ch]['state'] = 'DEAD'\n                queue.extend(self.dependents.get(ch, []))"
        )
        return (
            f"class {cls_name}:\n"
            '    """\n'
            "    带线性退避重试与死信级联取消的优先级 DAG 任务调度器：\n"
            "    - submit(job_id, priority, deps): 若 job_id 已存在返回 False。若任一依赖已处于 'DEAD' 状态，\n"
            "      该任务直接记为 'DEAD' 并返回 False；若所有依赖均已 'DONE'（或无依赖），状态设为 'READY'(ready_at=0)，否则设为 'PENDING'，返回 True。\n"
            "    - pop_ready(now): 在所有状态为 'READY' 且 ready_at <= now 的任务中，选出 priority 最高者（并列按 job_id 字典序最小），\n"
            "      将其状态改为 'RUNNING' 并返回 job_id；若无满足条件的任务则返回空字符串 ''。\n"
            "    - complete(job_id, now): 若任务处于 'RUNNING'，将其置为 'DONE'，检查所有 'PENDING' 后继任务：\n"
            "      若某后继的全部依赖均已 'DONE'，将其置为 'READY'(ready_at=now)。返回本次新解锁的 job_id 有序列表。\n"
            "    - fail(job_id, now): 若任务处于 'RUNNING'，令 attempts += 1。若 attempts <= max_retries，\n"
            "      状态回退为 'READY' 且令 ready_at = now + base_backoff * attempts，返回 'RETRY'；\n"
            "      否则置为 'DEAD'，并通过图遍历将所有直接和间接处于 'PENDING'/'READY' 的后代任务级联置为 'DEAD'，返回 'DEAD'。\n"
            "    - status(job_id): 返回任务当前状态字符串（不存在返回 'UNKNOWN'）。\n"
            '    """\n\n'
            f"    def __init__(self, base_backoff: int = {backoff}, max_retries: int = {retries}):\n"
            "        self.base_backoff = base_backoff\n"
            "        self.max_retries = max_retries\n"
            "        self.jobs: dict[str, dict] = {}\n"
            "        self.dependents: dict[str, list[str]] = {}\n\n"
            "    def submit(self, job_id: str, priority: int, deps: list[str]) -> bool:\n"
            "        if job_id in self.jobs:\n"
            "            return False\n"
            "        for d in deps:\n"
            "            self.dependents.setdefault(d, []).append(job_id)\n"
            "        if any(d in self.jobs and self.jobs[d]['state'] == 'DEAD' for d in deps):\n"
            "            self.jobs[job_id] = {'priority': priority, 'deps': list(deps), 'state': 'DEAD', 'ready_at': 0, 'attempts': 0}\n"
            "            return False\n"
            "        all_done = all(d in self.jobs and self.jobs[d]['state'] == 'DONE' for d in deps)\n"
            "        st = 'READY' if all_done else 'PENDING'\n"
            "        self.jobs[job_id] = {'priority': priority, 'deps': list(deps), 'state': st, 'ready_at': 0, 'attempts': 0}\n"
            "        return True\n\n"
            "    def pop_ready(self, now: int) -> str:\n"
            f"        ready = [jid for jid, info in self.jobs.items() if {s1}]\n"
            "        if not ready:\n"
            "            return ''\n"
            f"        chosen = min(ready, key=lambda jid: {s2})\n"
            "        self.jobs[chosen]['state'] = 'RUNNING'\n"
            "        return chosen\n\n"
            "    def complete(self, job_id: str, now: int) -> list[str]:\n"
            "        if job_id not in self.jobs or self.jobs[job_id]['state'] != 'RUNNING':\n"
            "            return []\n"
            "        self.jobs[job_id]['state'] = 'DONE'\n"
            "        unlocked: list[str] = []\n"
            "        for ch in self.dependents.get(job_id, []):\n"
            "            cinfo = self.jobs.get(ch)\n"
            "            if cinfo and cinfo['state'] == 'PENDING':\n"
            "                if all(d in self.jobs and self.jobs[d]['state'] == 'DONE' for d in cinfo['deps']):\n"
            "                    cinfo['state'] = 'READY'\n"
            "                    cinfo['ready_at'] = now\n"
            "                    unlocked.append(ch)\n"
            "        return sorted(unlocked)\n\n"
            "    def fail(self, job_id: str, now: int) -> str:\n"
            "        if job_id not in self.jobs or self.jobs[job_id]['state'] != 'RUNNING':\n"
            "            return 'INVALID'\n"
            "        info = self.jobs[job_id]\n"
            "        info['attempts'] += 1\n"
            f"        if {s3}:\n"
            "            info['state'] = 'READY'\n"
            "            info['ready_at'] = now + self.base_backoff * info['attempts']\n"
            "            return 'RETRY'\n"
            "        info['state'] = 'DEAD'\n"
            f"        {s4}\n"
            "        return 'DEAD'\n\n"
            "    def status(self, job_id: str) -> str:\n"
            "        return self.jobs[job_id]['state'] if job_id in self.jobs else 'UNKNOWN'\n"
        )

    raw_ops_list = [
        [("submit", ["j1", 5, []]), ("submit", ["j2", 9, []]), ("pop_ready", [0]),
         ("fail", ["j2", 1]), ("pop_ready", [2]), ("pop_ready", [1 + backoff])],
        [("submit", ["root", 10, []]), ("submit", ["mid", 8, ["root"]]), ("submit", ["leaf", 6, ["mid"]]),
         ("pop_ready", [0]), ("fail", ["root", 1]), ("pop_ready", [1 + backoff]), ("fail", ["root", 2 + backoff]),
         ("pop_ready", [2 + 3 * backoff]), ("fail", ["root", 3 + 3 * backoff]),
         ("status", ["mid"]), ("status", ["leaf"])],
    ]
    for _ in range(18):
        seq = [
            ("submit", ["a", rng.randint(1, 10), []]),
            ("submit", ["b", rng.randint(1, 10), []]),
            ("submit", ["c", rng.randint(1, 10), ["a"]]),
            ("submit", ["d", rng.randint(1, 10), ["c"]]),
        ]
        now = 0
        for _ in range(rng.randint(10, 16)):
            now += rng.randint(0, backoff)
            act = rng.choice(["pop_ready", "complete", "fail", "status"])
            j = rng.choice(["a", "b", "c", "d"])
            if act == "pop_ready":
                seq.append(("pop_ready", [now]))
            elif act in {"complete", "fail"}:
                seq.append((act, [j, now]))
            else:
                seq.append(("status", [j]))
        raw_ops_list.append(seq)

    return cls_name, _code(set()), _code(active_bugs), [[backoff, retries], raw_ops_list]


def _replay_class_trace(code_str: str, cls_name: str, init_args: list, ops: list) -> list:
    ns: dict = {}
    exec(compile(code_str, "<blueprint>", "exec"), ns, ns)
    inst = ns[cls_name](*init_args)
    outputs = []
    for m_name, m_args in ops:
        res = getattr(inst, m_name)(*m_args)
        if isinstance(res, tuple):
            res = list(res)
        outputs.append(res)
    return outputs


def generate_mini_bugfix_item(
    rng: random.Random, item_id: str, tier: int, bp_idx: int
) -> tuple[dict, str, str]:
    renderers = [
        _render_blueprint_c1,
        _render_blueprint_c2,
        _render_blueprint_c3,
        _render_blueprint_c4,
        _render_blueprint_c5,
    ]
    renderer = renderers[bp_idx % len(renderers)]
    num_bugs = {1: 1, 2: 2, 3: 3}[tier]

    while True:
        active_bugs = set(rng.sample([1, 2, 3, 4], k=num_bugs))
        cls_name, clean_src, buggy_src, trace_pack = renderer(rng, active_bugs)
        init_args, raw_ops_list = trace_pack

        failing_traces = []
        passing_or_mixed = []
        for ops in raw_ops_list:
            clean_outs = _replay_class_trace(clean_src, cls_name, init_args, ops)
            buggy_outs = _replay_class_trace(buggy_src, cls_name, init_args, ops)
            steps = [[op[0], op[1], exp] for op, exp in zip(ops, clean_outs)]
            if clean_outs != buggy_outs:
                div_idx = next(i for i, (a, b) in enumerate(zip(clean_outs, buggy_outs)) if a != b)
                failing_traces.append((steps, div_idx, buggy_outs[div_idx]))
            else:
                passing_or_mixed.append(steps)

        if len(failing_traces) >= 4:
            break

    pub_pair = failing_traces[:2]
    hidden_pool = [t[0] for t in failing_traces[2:]] + passing_or_mixed
    while len(hidden_pool) < 10:
        hidden_pool.append(failing_traces[-1][0])
    hidden_ten = hidden_pool[:10]

    all_traces = []
    pub_reports = []
    for idx, (steps, div_i, got_val) in enumerate(pub_pair, start=1):
        tag = f"public_repro_{idx}"
        all_traces.append({"tag": tag, "init_args": init_args, "steps": steps})
        prefix_calls = ", ".join(
            f"{m}({', '.join(repr(a) for a in args)})" for m, args, _ in steps[: div_i + 1]
        )
        m_fail, _, exp_val = steps[div_i]
        pub_reports.append(
            f"- 复现用例 #{idx}: 初始化 `{cls_name}({', '.join(repr(x) for x in init_args)})` 后依次执行:\n"
            f"  `{prefix_calls}`\n"
            f"  在第 {div_i + 1} 步 `{m_fail}` 处断言失败：期望返回 `{exp_val!r}`，当前代码实际返回 `{got_val!r}`。"
        )

    for idx, steps in enumerate(hidden_ten, start=1):
        all_traces.append({"tag": f"hidden_regression_{idx}", "init_args": init_args, "steps": steps})

    prompt = (
        f"[Track C: Stateful Mini-BugFix | Module: {cls_name} | Tier {tier}]\n"
        f"下方有状态模块 `{cls_name}` 存在 {num_bugs} 处违背文档契约的边界或状态同步缺陷：\n\n"
        f"```python\n{buggy_src.strip()}\n```\n\n"
        "### 线上崩溃与回归复现摘要\n"
        + "\n".join(pub_reports)
        + f"\n\n请定位并修复模块中的全部缺陷（保持类名 `{cls_name}` 及所有公开方法签名不变，严禁引入非标准库依赖），"
        "将修复后的完整类源码包裹在 <answer>...</answer> 中输出。"
    )
    item = {
        "id": item_id,
        "track": "mini_bugfix",
        "tier": tier,
        "problem": prompt,
        "verifier_spec": {
            "track": "mini_bugfix",
            "class_name": cls_name,
            "traces": all_traces,
        },
    }
    return item, clean_src, buggy_src


# ==================== 450 题分层配额调度与自检落盘 ====================
SPLIT_QUOTAS = {
    "smoke": {
        "micro_dsl": [(1, 5)],
        "sat_puzzle": [(1, 5)],
        "mini_bugfix": [(1, 5)],
    },
    "dev": {
        "micro_dsl": [(1, 20), (2, 25)],
        "sat_puzzle": [(1, 20), (2, 25)],
        "mini_bugfix": [(1, 20), (2, 25)],
    },
    "val": {
        "micro_dsl": [(2, 34)],
        "sat_puzzle": [(2, 33)],
        "mini_bugfix": [(2, 33)],
    },
    "test": {
        "micro_dsl": [(2, 50), (3, 16)],
        "sat_puzzle": [(2, 50), (3, 17)],
        "mini_bugfix": [(2, 50), (3, 17)],
    },
}


def build_all_splits(out_dir: Path, seed: int = 2026, run_self_check: bool = True) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    vault_dir = out_dir / "held_out_test"
    vault_dir.mkdir(parents=True, exist_ok=True)

    split_payloads: dict[str, list[dict]] = collections.defaultdict(list)
    verify_jobs: list[tuple[dict, str, bool]] = []
    counters = collections.Counter()

    for split_name, track_plan in SPLIT_QUOTAS.items():
        split_items: list[dict] = []
        for track, tier_counts in track_plan.items():
            for tier, count in tier_counts:
                for _ in range(count):
                    counters[track] += 1
                    idx = counters[track]
                    item_id = f"{track}_t{tier}_{idx:03d}"

                    if track == "micro_dsl":
                        item, golden = generate_micro_dsl_item(rng, item_id, tier)
                        verify_jobs.append((item, f"<answer>\n```python\n{golden}\n```\n</answer>", True))
                    elif track == "sat_puzzle":
                        item, golden = generate_sat_puzzle_item(rng, item_id, tier, idx)
                        verify_jobs.append((item, f"<answer>{golden}</answer>", True))
                    else:
                        item, clean_src, buggy_src = generate_mini_bugfix_item(rng, item_id, tier, idx)
                        verify_jobs.append((item, f"<answer>\n```python\n{clean_src}\n```\n</answer>", True))
                        verify_jobs.append((item, f"<answer>\n```python\n{buggy_src}\n```\n</answer>", False))

                    split_items.append(item)

        rng.shuffle(split_items)
        split_payloads[split_name] = split_items

    if run_self_check:
        print(f"[Build-Dataset] 正在通过宿主机 Verifier 执行 {len(verify_jobs)} 项双向契约自检...")
        verifier = Verifier(out_dir)

        def _check_job(job: tuple[dict, str, bool]) -> None:
            itm, ans, expected_ok = job
            ok, fb = verifier.verify(itm, ans)
            if ok != expected_ok:
                raise RuntimeError(
                    f"自检未通过 [{itm['id']}] expected={expected_ok}, got={ok}, feedback={fb}"
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_check_job, verify_jobs))
        print("[Build-Dataset] 100% 双向契约自检通过（450 道正解全过 + 150 道缺陷原码全拦截）！")

    for split_name in ("smoke", "dev", "val"):
        target = out_dir / f"{split_name}.jsonl"
        with target.open("w", encoding="utf-8") as f:
            for item in split_payloads[split_name]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    vault_path = vault_dir / "test_vault.jsonl.gz"
    with gzip.open(vault_path, "wt", encoding="utf-8", compresslevel=9) as gz:
        for item in split_payloads["test"]:
            gz.write(json.dumps(item, ensure_ascii=False) + "\n")

    vault_sha256 = hashlib.sha256(vault_path.read_bytes()).hexdigest()
    summary_matrix: dict[str, dict[str, int]] = {}
    for s_name, items in split_payloads.items():
        dist = collections.Counter(f"{it['track']}:tier_{it['tier']}" for it in items)
        summary_matrix[s_name] = {"total": len(items), **dict(sorted(dist.items()))}

    manifest = {
        "seed": seed,
        "total_problems": sum(len(v) for v in split_payloads.values()),
        "test_vault_path": "held_out_test/test_vault.jsonl.gz",
        "test_vault_sha256": vault_sha256,
        "splits": summary_matrix,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Build-Dataset] 数据集已写入 {out_dir} | 终测集 SHA-256: {vault_sha256[:16]}...")
    for s_name in ("smoke", "dev", "val", "test"):
        print(f"  - {s_name:5s}: {len(split_payloads[s_name]):3d} 题")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gödel RSI t=0 Parametric Dataset Builder")
    parser.add_argument("--out-dir", default="data", help="输出数据集目录（默认 ./data）")
    parser.add_argument("--seed", type=int, default=2026, help="确定性随机种子")
    parser.add_argument("--skip-verify", action="store_true", help="跳过生成期 Verifier 自检")
    args = parser.parse_args()

    build_all_splits(
        out_dir=Path(args.out_dir).resolve(),
        seed=args.seed,
        run_self_check=not args.skip_verify,
    )


if __name__ == "__main__":
    main()

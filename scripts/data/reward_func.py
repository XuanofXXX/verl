"""
通用 reward 函数: ground_truth 字段级匹配 + format score。

适用 verl 低/高版本,签名固定为:
    compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs)

设计:
  - format_score: <think>...</think> 包裹 (0.5) + answer 是合法 JSON (0.5),取值 [0, 1]。
  - rightness_score: 以 ground_truth JSON 的字段为基准,逐字段与 pred JSON 比对,
    命中比例 = matched / total,取值 [0, 1]。单字段任务退化为精确匹配。
  - final = rightness_score + format_score。

通用做法不按 data_source 分支,各任务的 gold key 由 ground_truth 自身决定,
因此新增任务无需改本文件,只要 ground_truth 存的是标准 JSON 字符串即可。
"""

import ast
import json
import re

_THINK_RE = re.compile(r"<think>(.*?)</think>\s*(.*)", re.DOTALL)

# 权重(可调)
W_THINK = 0.5
W_JSON = 0.5


def _parse_json_lenient(text):
    """从 text 中尽量解析出一个 dict。返回 (obj, ok)。"""
    if not text:
        return {}, False
    s = text.strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {}, False
    frag = s[start:end + 1]

    # 1) 严格 json
    try:
        obj = json.loads(frag)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    # 2) 单引号 -> 双引号
    try:
        obj = json.loads(frag.replace("'", '"'))
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    # 3) ast.literal_eval(兼容 Python 字面量: True/False/None/单引号)
    try:
        obj = ast.literal_eval(frag)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    # 4) 给无引号的 key 补双引号后再试
    try:
        fixed = re.sub(r'([{,]\s*)([^\s",:\'{}][^:}]*?)(\s*:)', r'\1"\2"\3', frag)
        fixed = fixed.replace("'", '"')
        obj = json.loads(fixed)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    return {}, False


def _extract_answer(solution_str):
    """返回 (think, answer, think_present)。无 think 标签时整段当作 answer。"""
    m = _THINK_RE.search(solution_str or "")
    if m:
        return m.group(1).strip(), m.group(2).strip(), True
    return "", (solution_str or "").strip(), False


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    think, answer, think_present = _extract_answer(solution_str)
    pred_obj, pred_json_ok = _parse_json_lenient(answer)
    gt_obj, gt_json_ok = _parse_json_lenient(ground_truth)

    # ---- format score ----
    format_score = 0.0
    if think_present:
        format_score += W_THINK
    if pred_json_ok:
        format_score += W_JSON

    # ---- rightness score (字段级匹配) ----
    rightness_score = 0.0
    if gt_json_ok and pred_json_ok and gt_obj:
        total = len(gt_obj)
        if total:
            matched = sum(1 for k, v in gt_obj.items() if pred_obj.get(k) == v)
            rightness_score = matched / total

    final_score = rightness_score + format_score
    return {
        "score": final_score,
        "rightness_score": rightness_score,
        "format_score": format_score,
        "think_present": think_present,
        "json_ok": pred_json_ok,
    }


if __name__ == "__main__":
    # 自测
    cases = [
        ("<think>分析</think>\n{\"存在其他骑手取错餐\": \"通过\"}",
         "{\"存在其他骑手取错餐\": \"通过\"}"),
        ("<think>分析</think>\n{\"存在其他骑手取错餐\": \"驳回\"}",
         "{\"存在其他骑手取错餐\": \"通过\"}"),
        ("{\"是否诱导\": \"是\", \"诱导场景\": \"无\"}",
         "{\"是否诱导\": \"是\", \"诱导场景\": \"无\", \"是否用户责任\": \"否\"}"),
        ("没有 think 也没有 json 的胡言乱语",
         "{\"骑手的诉求类别\": \"咨询\"}"),
        ("<think></think>\n{'是否虚假点':'是','是否骑手责任':'否'}",
         "{'是否虚假点':'是','是否骑手责任':'是'}"),
    ]
    for pred, gt in cases:
        print(json.dumps(compute_score("x", pred, gt), ensure_ascii=False))

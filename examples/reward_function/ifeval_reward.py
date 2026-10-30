"""Dependency-free rule-based reward for AllenAI IF_multi_constraints_upto5.

Set CUSTOM_REWARD_FUNCTION_PATH to this file.  ``compute_score`` returns the
fraction of IFEval atomic constraints passed, plus useful diagnostics.
"""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections import Counter
from typing import Any

from verl.utils.reward_score import default_compute_score

WORD = re.compile(r"[\w]+(?:['’][\w]+)?", re.UNICODE)
SENT = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")


def words(s):
    return WORD.findall(s.lower())


def sents(s):
    return [x.strip() for x in SENT.findall(s) if x.strip()]


def paras(s):
    return [x.strip() for x in re.split(r"\n\s*\n", s.strip()) if x.strip()]


def rel(x, n, op):
    return {"less than": x < n, "at most": x <= n, "at least": x >= n, "more than": x > n, "exactly": x == n}.get(
        op.lower(), x == n
    )


def edge(s, first):
    w = words(s)
    return (w[0] if first else w[-1]) if w else ""


def has(s, w):
    return re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", s, re.I) is not None


def count(s, w):
    return len(re.findall(r"(?<!\w)" + re.escape(w) + r"(?!\w)", s, re.I))


def lang_ok(s, lang):
    cs = [c for c in s if c.isalpha()]
    if not cs:
        return False
    if lang.lower() in {"hi", "hindi"}:
        return sum("DEVANAGARI" in unicodedata.name(c, "") for c in cs) / len(cs) > 0.8
    if lang.lower() in {"en", "english"}:
        return sum(c.isascii() for c in cs) / len(cs) > 0.95
    if lang.lower() in {"vi", "vietnamese"}:
        return any(c in "ăâđêôơưĂÂĐÊÔƠƯ" for c in s)
    return False


def check(i: str, k: dict | None, r: str) -> bool:
    k = k or {}
    w = words(r)
    ss = sents(r)
    if i == "last_word:last_word_answer":
        return edge(r, False) == k["last_word"].lower()
    if i == "first_word:first_word_answer":
        return edge(r, True) == k["first_word"].lower()
    if i == "last_word:last_word_sent":
        return bool(ss) and all(edge(x, False) == k["last_word"].lower() for x in ss)
    if i == "first_word:first_word_sent":
        return bool(ss) and all(edge(x, True) == k["first_word"].lower() for x in ss)
    if i == "length_constraints:number_words":
        return rel(len(w), k["num_words"], k["relation"])
    if i == "length_constraints:number_sentences":
        return rel(len(ss), k["num_sentences"], k["relation"])
    if i == "length_constraints:number_paragraphs":
        return len(paras(r)) == k["num_paragraphs"]
    if i == "length_constraints:nth_paragraph_first_word":
        p = paras(r)
        n = k["nth_paragraph"] - 1
        return len(p) == k["num_paragraphs"] and n < len(p) and edge(p[n], True) == k["first_word"].lower()
    if i == "keywords:existence":
        return all(has(r, x) for x in k["keywords"])
    if i == "keywords:forbidden_words":
        return not any(has(r, x) for x in k["forbidden_words"])
    if i == "keywords:exclude_word_harder":
        return not has(r, k["keyword"])
    if i == "keywords:word_once":
        return count(r, k["keyword"]) == 1
    if i in {"keywords:frequency", "keywords:word_count_different_numbers"}:
        return rel(count(r, k["keyword"]), k["frequency"], k["relation"])
    if i == "keywords:letter_frequency":
        return rel(r.lower().count(k["letter"].lower()), k["let_frequency"], k["let_relation"])
    if i == "keywords:keyword_specific_position":
        n, m = k["n"] - 1, k["m"] - 1
        return n < len(ss) and m < len(words(ss[n])) and words(ss[n])[m] == k["keyword"].lower()
    if i == "keywords:start_end":
        return edge(r, True) == edge(r, False)
    if i == "keywords:palindrome":
        return any(len(x) > 1 and x == x[::-1] for x in w)
    if i == "keywords:no_adjacent_consecutive":
        return all(abs(ord(a[0]) - ord(b[0])) != 1 for a, b in zip(w, w[1:], strict=False))
    if i == "letters:letter_counting":
        return rel(sum(c.isalpha() for c in r), k["N"], k["relation"])
    if i == "letters:letter_counting2":
        return rel(r.lower().count(k["letter"].lower()), k["let_frequency"], k["let_relation"])
    if i == "punctuation:no_comma":
        return "," not in r
    if i == "punctuation:punctuation_dot":
        return "." not in r
    if i == "punctuation:punctuation_exclamation":
        return "!" not in r
    if i == "change_case:english_lowercase":
        return r == r.lower()
    if i == "change_case:english_capital":
        return r == r.upper()
    if i == "change_case:capital_word_frequency":
        return rel(len(re.findall(r"(?<!\w)[A-Z]+(?!\w)", r)), k["capital_frequency"], k["capital_relation"])
    if i == "count:lowercase_counting":
        return all(x <= k["N"] for x in Counter(w).values())
    if i == "count:count_unique":
        return len(w) == len(set(w))
    if i == "count:count_increment_word":
        return count(r, k["keyword1"]) == 1 and count(r, k["keyword2"]) == 2
    if i == "detectable_format:title":
        return re.search(r"(?m)^<<[^<>\n]+>>", r) is not None
    if i == "detectable_format:json_format":
        try:
            json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", r.strip(), flags=re.I))
            return True
        except json.JSONDecodeError:
            return False
    if i == "detectable_format:square_brackets":
        x = re.findall(r"\S+", r)
        return bool(x) and all(re.fullmatch(r"\[[^\[\]\s]+\]", a) for a in x)
    if i == "detectable_format:sentence_hyphens":
        return bool(r) and " " not in r and "-" in r
    if i == "detectable_format:bigram_wrapping":
        x = re.findall(r"<<([^<>]+)>>", r)
        return bool(x) and not re.sub(r"<<[^<>]+>>", "", r).strip() and all(len(words(a)) == 2 for a in x)
    if i == "detectable_format:number_bullet_lists":
        return len(re.findall(r"(?m)^\s*[-*+]\s+", r)) == k["num_bullets"]
    if i == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"(?<!\*)\*[^*\n]+\*(?!\*)", r)) >= k["num_highlights"]
    if i == "detectable_format:multiple_sections":
        return len(re.findall(r"(?mi)^\s*" + re.escape(k["section_spliter"]) + r"\s+\d+", r)) == k["num_sections"]
    if i == "detectable_format:constrained_response":
        return re.sub(r"[.!?\s]+$", "", r.lower().strip()) in {
            "my answer is yes",
            "my answer is no",
            "my answer is maybe",
            "i think yes",
            "i think no",
            "i think maybe",
        }
    if i == "detectable_content:postscript":
        return k["postscript_marker"].lower() in r.lower()
    if i == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", r)) >= k["num_placeholders"]
    if i == "startend:end_checker":
        return r.rstrip().endswith(k["end_phrase"])
    if i == "startend:quotation":
        return len(r.strip()) >= 2 and r.strip()[0] == r.strip()[-1] == '"'
    if i == "language:response_language":
        return lang_ok(r, k["language"])
    if i in {"copy:copy", "copy:copying_simple"}:
        return r.strip() == k["prompt_to_repeat"].strip()
    if i == "copy:copying_multiple":
        return r.count(k["prompt_to_repeat"]) == k["N"]
    if i == "copy:repeat_phrase":
        target, n = words(k["phrase"]), k["small_n"]
        return (
            sum(
                sum(a != b for a, b in zip(x, target, strict=False)) == 1
                for x in (w[j : j + len(target)] for j in range(len(w) - len(target) + 1))
            )
            == n
        )
    if i == "combination:repeat_prompt":
        return r.startswith(k["prompt_to_repeat"])
    if i == "new:copy_span_idx":
        return r.strip() == k["prompt_to_repeat"][k["n_start"] : k["n_end"] + 1]
    if i == "combination:two_responses":
        return r.count("******") == 1
    if i == "count:counting_composition":
        p = [x.strip() for x in re.split(r"\n\s*\* \* \*\s*\n", r.strip()) if x.strip()]
        return len(p) == k["n_sent"] and all(
            len(sents(x)) == k["n_sent"] and all(len(words(y)) == k["n_words"] for y in sents(x)) for x in p
        )
    if i in {"paragraphs:paragraphs", "paragraphs:paragraphs2"}:
        return len(paras(r)) == 2
    raise KeyError(i)


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None, **kwargs) -> dict[str, Any]:
    """Score IFEval samples and delegate other dataset sources to verl.

    A custom reward function replaces verl's global scorer. Validation, replay,
    or mixed datasets can therefore still send e.g. ``openai/gsm8k`` here.
    """
    if str(data_source) != "ifeval":
        return default_compute_score(
            data_source=str(data_source),
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            **kwargs,
        )
    results = []
    errors = []
    for group in ast.literal_eval(ground_truth):
        for i, k in zip(group["instruction_id"], group["kwargs"], strict=True):
            try:
                results.append(check(i, k, solution_str))
            except (KeyError, TypeError, ValueError, IndexError):
                results.append(False)
                errors.append(i)
    passed, total = sum(results), len(results)
    score = passed / total if total else 0.0
    # Every value returned here is collected by verl's validation metric
    # bootstrapper and therefore must be scalar. Returning ``errors`` itself
    # (usually ``[]``) makes NumPy construct an empty trailing dimension;
    # ``np.max`` in best-of-N validation then fails on a zero-size array.
    return {
        "score": score,
        "constraint_pass_rate": score,
        "all_constraints_passed": float(passed == total and total > 0),
        "passed_constraints": passed,
        "num_constraints": total,
        "unsupported_or_malformed_count": len(errors),
    }

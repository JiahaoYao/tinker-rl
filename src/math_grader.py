"""Math answer extraction and equivalence grading utilities.

Combines fast string normalization (mathd), sympy simplification, and
HuggingFace `math_verify` for robust grading across GSM8K, MATH, AMC23,
and AIME benchmarks.
"""

from __future__ import annotations

import re
from typing import Optional

import sympy
from pylatexenc import latex2text
from sympy.parsing import sympy_parser


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    for prefix in ("\\boxed{", "\\fbox{"):
        if s.startswith(prefix) and s.endswith("}"):
            return s[len(prefix) : -1]
    return None


def strip_thinking(text: str) -> str:
    """Return only the final assistant text block if Inkling2 thinking tags are present."""
    if "<|content_text|>" in text:
        part = text.split("<|content_text|>")[-1]
        for end_tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
            if end_tok in part:
                part = part.split(end_tok)[0]
        return part.strip()
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text


def extract_answer(text: str) -> Optional[str]:
    """Extract the final answer from model output, preferring the non-thinking final text."""
    visible = strip_thinking(text)
    boxed = remove_boxed(last_boxed_only_string(visible))
    if boxed is not None:
        return boxed.strip()
    # Fallback: check full text in case model boxed inside thinking or truncated right before final text
    if visible != text:
        boxed = remove_boxed(last_boxed_only_string(text))
        if boxed is not None:
            return boxed.strip()
    return None


def _strip_string(string: str) -> str:
    def _fix_fracs(s: str) -> str:
        substrs = s.split("\\frac")
        new_str = substrs[0]
        if len(substrs) > 1:
            for substr in substrs[1:]:
                new_str += "\\frac"
                if not substr:
                    continue
                if substr[0] == "{":
                    new_str += substr
                else:
                    if len(substr) < 2:
                        return s
                    a, b = substr[0], substr[1]
                    if b != "{":
                        new_str += "{" + a + "}{" + b + "}" + substr[2:]
                    else:
                        new_str += "{" + a + "}" + b + substr[2:]
        return new_str

    def _fix_a_slash_b(s: str) -> str:
        if len(s.split("/")) != 2:
            return s
        a, b = s.split("/")
        try:
            ia, ib = int(a), int(b)
            if s == f"{ia}/{ib}":
                return f"\\frac{{{ia}}}{{{ib}}}"
        except Exception:
            pass
        return s

    def _fix_sqrt(s: str) -> str:
        if "\\sqrt" not in s:
            return s
        splits = s.split("\\sqrt")
        new_str = splits[0]
        for split in splits[1:]:
            if split and split[0] != "{":
                new_str += "\\sqrt{" + split[0] + "}" + split[1:]
            else:
                new_str += "\\sqrt" + split
        return new_str

    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "").replace("\\%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def mathd_normalize_answer(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None
    answer = str(answer).strip()
    try:
        m = re.search(r"^\\text\{(?P<text>.+?)\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


def _normalize_numeric_str(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-7:
            return str(int(round(val)))
    except Exception:
        pass
    return s


_MATH_VERIFY_CFG = None


def _grade_math_verify(given: str, gold: str) -> bool:
    global _MATH_VERIFY_CFG
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        if _MATH_VERIFY_CFG is None:
            _MATH_VERIFY_CFG = [LatexExtractionConfig(), ExprExtractionConfig()]

        def _wrap(s: str) -> str:
            s = str(s).strip()
            if s.startswith("\\boxed{") and s.endswith("}"):
                return s
            return f"\\boxed{{{s}}}"

        gt_parsed = parse(_wrap(gold), extraction_config=_MATH_VERIFY_CFG)
        ans_parsed = parse(_wrap(given), extraction_config=_MATH_VERIFY_CFG)
        return bool(verify(gt_parsed, ans_parsed))
    except Exception:
        return False


def grade_answer(given_answer: Optional[str], ground_truth: object) -> bool:
    """Return True if given_answer is mathematically equivalent to ground_truth."""
    if given_answer is None or ground_truth is None:
        return False

    # Support list-valued ground truths (e.g. Minerva & OlympiadBench store answers as ['10\n'])
    if isinstance(ground_truth, (list, tuple)):
        return any(grade_answer(given_answer, item) for item in ground_truth)

    gold = str(ground_truth).strip()
    if gold.startswith("[") and gold.endswith("]"):
        try:
            import ast

            parsed_list = ast.literal_eval(gold)
            if isinstance(parsed_list, (list, tuple)) and parsed_list:
                return any(grade_answer(given_answer, item) for item in parsed_list)
        except Exception:
            pass
    if "\\boxed" in gold:
        extracted_gold = remove_boxed(last_boxed_only_string(gold))
        if extracted_gold is not None:
            gold = extracted_gold.strip()
    if gold.startswith("$") and gold.endswith("$") and len(gold) > 2:
        gold = gold[1:-1].strip()

    given = str(given_answer).strip()
    if not given:
        return False

    # 1. Exact or simple numeric match (handles 142.0 == 142, 1,200 == 1200)
    if given == gold or _normalize_numeric_str(given) == _normalize_numeric_str(gold):
        return True

    # 2. Dan Hendrycks mathd string normalization
    if mathd_normalize_answer(given) == mathd_normalize_answer(gold):
        return True

    # 3. HuggingFace math_verify (latex2sympy2 + sympy)
    if _grade_math_verify(given, gold):
        return True

    # 4. Fallback sympy parse via latex2text
    try:
        g_txt = latex2text.LatexNodes2Text().latex_to_text(gold).replace("^", "**")
        a_txt = latex2text.LatexNodes2Text().latex_to_text(given).replace("^", "**")
        diff = sympy_parser.parse_expr(f"({g_txt})-({a_txt})")
        if sympy.simplify(diff) == 0:
            return True
    except Exception:
        pass

    return False

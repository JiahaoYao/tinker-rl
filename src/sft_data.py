"""Streaming HuggingFace / Jackrong Distillation & Local RFT SFT Dataset Loader + Inkling2 Datum Builder.

Supports uniform parsing, effort-level conditioning, boxed-answer normalization,
and Inkling2 native `<|content_thinking|>` + `<|content_text|>` rendering across:

  - `Jackrong/DeepSeek-V4-Pro-Distilled-200K` (config=`Math` or `STEM`, split=`train`)
  - `Jackrong/Claude-opus-4.7-TraceInversion-5000x` (split=`train`)
  - `Jackrong/DeepSeek-V4-Distill-8000x` (split=`train`)
  - `Jackrong/GPT-OSS-120B-Distilled-Reasoning-math` (split=`train`)
  - Local JSONL / JSON files via `local:/path/to/rft.jsonl` (e.g. from `src/rft_generate.py`)

All HuggingFace datasets are loaded in streaming mode so 200K-row corpora are never
downloaded in full when capped by `max_examples`.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import training_example_to_tinker_model_input_and_weights

MATH_BOXED_INSTRUCTION = (
    "Solve the following math problem step by step. Put your final answer inside \\boxed{}."
)

_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_OPEN_THINK_RE = re.compile(r"^\s*<think>\s*", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"\s*</think>\s*$", re.IGNORECASE)

_INKLING_THINK_RE = re.compile(
    r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.DOTALL
)
_INKLING_TEXT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)

_BOXED_PRESENT_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_STANDALONE_MATH_RE = re.compile(
    r"^\s*(?:"
    r"\\\((?P<paren>.+?)\\\)"
    r"|\\\[(?P<bracket>.+?)\\\]"
    r"|\$\$(?P<ddollar>.+?)\$\$"
    r"|(?<!\\)\$(?P<dollar>[^$\n]+?)(?<!\\)\$"
    r")\s*\.?\s*$",
    re.DOTALL,
)
_ANY_MATH_BLOCK_RE = re.compile(
    r"\$\$(?P<ddollar>.+?)\$\$"
    r"|\\\[(?P<bracket>.+?)\\\]"
    r"|\\\((?P<paren>.+?)\\\)"
    r"|(?<!\\)(?<!\$)\$(?P<dollar>[^$\n]+?)(?<!\\)\$(?!\$)",
    re.DOTALL,
)
_TRAILING_PUNCT_RE = re.compile(r"^[\s\.\!\*]*$")
_FINAL_ANSWER_CUE_RE = re.compile(
    r"(?P<prefix>^(?:[^\n]*?\b(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*(?:\*\*)?\s*))"
    r"(?P<val>[^\n]{1,96}?)"
    r"(?P<suffix>\s*(?:\*\*)?\.?\s*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DatasetSpec:
    """Specification for a HuggingFace streaming or `local:` JSONL/JSON dataset source."""

    repo: str
    config: str | None = None
    split: str = "train"
    weight: float = 1.0
    domain_filter: tuple[str, ...] | None = None
    normalize_boxed: bool | None = None
    append_boxed_instruction: bool | None = None


# Convenient aliases for Jackrong's distillation releases
DATASET_PRESETS: dict[str, DatasetSpec] = {
    "deepseek_v4_pro_math": DatasetSpec(
        repo="Jackrong/DeepSeek-V4-Pro-Distilled-200K",
        config="Math",
        split="train",
    ),
    "deepseek_v4_pro_stem": DatasetSpec(
        repo="Jackrong/DeepSeek-V4-Pro-Distilled-200K",
        config="STEM",
        split="train",
    ),
    "claude47_traceinversion": DatasetSpec(
        repo="Jackrong/Claude-opus-4.7-TraceInversion-5000x",
        config=None,
        split="train",
    ),
    "deepseek_v4_distill_8k": DatasetSpec(
        repo="Jackrong/DeepSeek-V4-Distill-8000x",
        config=None,
        split="train",
    ),
    "gpt_oss_120b_math": DatasetSpec(
        repo="Jackrong/GPT-OSS-120B-Distilled-Reasoning-math",
        config=None,
        split="train",
    ),
    "jackrong-coding-deepseek-v41": DatasetSpec(
        repo="Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill",
        config=None,
        split="train",
        normalize_boxed=False,
        append_boxed_instruction=False,
    ),
    "jackrong-coding-python-blend": DatasetSpec(
        repo="Jackrong/Competitive-Programming-python-blend",
        config=None,
        split="train",
        normalize_boxed=False,
        append_boxed_instruction=False,
    ),
}


@dataclass
class SFTExample:
    """Normalized single-turn reasoning SFT example."""

    user_text: str
    thinking_text: str
    answer_text: str
    system_text: str | None = None
    source: str = ""
    domain: str = ""
    example_id: str = ""


@dataclass
class PreparedSFTExample:
    """Tokenized & next-token-shifted SFT example ready for Tinker cross_entropy or KL-SFT."""

    datum: tinker.Datum
    total_tokens: int
    assistant_tokens: int
    source: str = ""
    domain: str = ""
    example_id: str = ""


@dataclass
class SFTLoadStats:
    """Accounting summary for streaming dataset curation."""

    scanned: int = 0
    kept: int = 0
    skipped_parse: int = 0
    skipped_domain: int = 0
    skipped_empty_thinking: int = 0
    skipped_thinking_too_long: int = 0
    skipped_empty_answer: int = 0
    skipped_no_boxed: int = 0
    skipped_too_long: int = 0
    per_source_kept: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "kept": self.kept,
            "skipped_parse": self.skipped_parse,
            "skipped_domain": self.skipped_domain,
            "skipped_empty_thinking": self.skipped_empty_thinking,
            "skipped_thinking_too_long": self.skipped_thinking_too_long,
            "skipped_empty_answer": self.skipped_empty_answer,
            "skipped_no_boxed": self.skipped_no_boxed,
            "skipped_too_long": self.skipped_too_long,
            "per_source_kept": dict(self.per_source_kept),
        }


def strip_think_tags(text: str) -> str:
    """Remove wrapping `<think>` / `</think>` tags from a reasoning trace."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = _OPEN_THINK_RE.sub("", s)
    s = _CLOSE_THINK_RE.sub("", s)
    return s.strip()


def split_think_and_answer(text: str) -> tuple[str, str]:
    """Split an assistant response containing `<think>...</think>` or Inkling2 tags into `(thinking, answer)`.

    Handles:
      - Standard `<think>...</think>\\n\\n<answer>` (including multiple think blocks)
      - Native Inkling2 `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...`
      - Missing opening `<think>` with closing `</think>` (e.g. prompt-prefilled think tag)
      - Unclosed `<think>...` (returns `(thinking, "")` so incomplete traces can be filtered)
      - Plain responses without think tags (returns `("", text.strip())`)
    """
    raw = str(text or "").strip()
    if not raw:
        return "", ""

    # Native Inkling2 thinking/text tags
    if "<|content_thinking|>" in raw or "<|content_text|>" in raw:
        think_parts = [m.group(1).strip() for m in _INKLING_THINK_RE.finditer(raw) if m.group(1).strip()]
        thinking = "\n\n".join(think_parts).strip()
        text_matches = list(_INKLING_TEXT_RE.finditer(raw))
        answer = text_matches[-1].group(1).strip() if text_matches else ""
        for tok in ("<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"):
            answer = answer.replace(tok, "").strip()
        return thinking, answer

    matches = list(_THINK_PAIR_RE.finditer(raw))
    if matches:
        thinking_parts = [m.group(1).strip() for m in matches if m.group(1).strip()]
        thinking = "\n\n".join(thinking_parts).strip()
        answer = raw[matches[-1].end() :].strip()
        # Clean any stray tags in the answer tail
        answer = re.sub(r"</?think>", "", answer, flags=re.IGNORECASE).strip()
        return thinking, answer

    # Case: closing </think> without opening <think>
    close_match = re.search(r"</think>", raw, flags=re.IGNORECASE)
    if close_match is not None:
        thinking = strip_think_tags(raw[: close_match.start()])
        answer = raw[close_match.end() :].strip()
        return thinking, answer

    # Case: opening <think> without closing </think> (truncated teacher trace)
    open_match = re.search(r"<think>", raw, flags=re.IGNORECASE)
    if open_match is not None:
        thinking = raw[open_match.end() :].strip()
        return thinking, ""

    return "", raw


def has_boxed_answer(text: str) -> bool:
    """Return True if `text` contains a well-formed `\\boxed{...}` (or `\\fbox{...}`)."""
    s = str(text or "")
    if not _BOXED_PRESENT_RE.search(s):
        return False
    idx = s.rfind("\\boxed")
    if idx < 0:
        idx = s.rfind("\\fbox")
    if idx < 0:
        return False
    depth = 0
    for ch in s[idx:]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def _is_boxable_math_inner(inner: str) -> bool:
    """Heuristic check that an extracted LaTeX span is a concise final answer, not a long proof block."""
    s = inner.strip()
    if not s or len(s) > 160:
        return False
    if len(s.splitlines()) > 3:
        return False
    if "\\begin{" in s and not any(
        env in s for env in ("\\begin{pmatrix}", "\\begin{bmatrix}", "\\begin{vmatrix}", "\\begin{cases}")
    ):
        return False
    return True


def _looks_like_bare_math_answer(text: str) -> bool:
    """Return True if a short single-line string looks like a bare math answer (e.g. `81`, `-3/4`, `(2, 5)`)."""
    s = text.strip().rstrip(".")
    if not s or "\n" in s or len(s) > 64:
        return False
    tokens = s.split()
    if len(tokens) > 4:
        return False
    # Reject obvious prose sentences
    if len(tokens) >= 3 and not any(c.isdigit() or c in "\\/^_=()[]{}+-<>|," for c in s):
        return False
    return bool(
        any(c.isdigit() or c in "\\/^_=()[]+" for c in s)
        or (len(tokens) == 1 and re.fullmatch(r"[A-Za-z0-9\-\.\+/,]+", s))
    )


def normalize_boxed_answer(answer_text: str) -> str:
    """Normalize an unboxed math answer into `\\boxed{...}` when an unambiguous final answer exists.

    Examples:
      - `\\(81\\)` -> `\\boxed{81}`
      - `$81$` / `$$81$$` / `\\[81\\]` -> `\\boxed{81}`
      - `81` -> `\\boxed{81}`
      - `Therefore, the answer is \\(81\\).` -> `Therefore, the answer is \\boxed{81}.`
      - `Step 1...\\n\\nFinal Answer: 42` -> `Step 1...\\n\\nFinal Answer: \\boxed{42}`
      - Already boxed answers (`\\boxed{...}`) are returned unchanged.
      - Pure prose with no extractable final math answer is returned unchanged (so
        `require_boxed=True` can filter it out cleanly).
    """
    s = str(answer_text or "").strip()
    if not s or has_boxed_answer(s):
        return s

    # 1. Entire answer is a standalone delimited math block: \(81\), $81$, $$81$$, \[81\]
    m_standalone = _STANDALONE_MATH_RE.match(s)
    if m_standalone is not None:
        inner = next((g for g in m_standalone.groups() if g is not None), "").strip()
        if _is_boxable_math_inner(inner):
            return f"\\boxed{{{inner}}}"

    # 2. Entire answer is a short bare math value (e.g. "81", "-3/4", "\\frac{1}{2}")
    if _looks_like_bare_math_answer(s):
        core = s[:-1].strip() if s.endswith(".") and not s.endswith("...") else s
        return f"\\boxed{{{core}}}"

    # 3. Answer ends with a delimited math block (inline or display), modulo trailing punctuation/bold
    matches = list(_ANY_MATH_BLOCK_RE.finditer(s))
    if matches:
        last_m = matches[-1]
        tail = s[last_m.end() :]
        if _TRAILING_PUNCT_RE.fullmatch(tail):
            inner = next((g for g in last_m.groups() if g is not None), "").strip()
            if _is_boxable_math_inner(inner):
                return f"{s[: last_m.start()]}\\boxed{{{inner}}}{tail}"

    # 4. Check the last non-empty line for an explicit "Final Answer: ..." cue or bare math line
    lines = s.splitlines()
    last_idx = len(lines) - 1
    while last_idx >= 0 and not lines[last_idx].strip():
        last_idx -= 1
    if last_idx >= 0:
        last_line = lines[last_idx]
        m_cue = _FINAL_ANSWER_CUE_RE.match(last_line)
        if m_cue is not None:
            raw_val = m_cue.group("val").strip()
            # Strip optional math delimiters around the cued answer value
            m_val_math = _STANDALONE_MATH_RE.match(raw_val)
            if m_val_math is not None:
                inner = next((g for g in m_val_math.groups() if g is not None), "").strip()
                if _is_boxable_math_inner(inner):
                    lines[last_idx] = f"{m_cue.group('prefix')}\\boxed{{{inner}}}{m_cue.group('suffix')}"
                    return "\n".join(lines)
            elif _looks_like_bare_math_answer(raw_val):
                core = raw_val[:-1].strip() if raw_val.endswith(".") else raw_val
                lines[last_idx] = f"{m_cue.group('prefix')}\\boxed{{{core}}}{m_cue.group('suffix')}"
                return "\n".join(lines)

        # Standalone short bare math value on the final line after multi-line derivation
        if last_idx > 0 and _looks_like_bare_math_answer(last_line.strip()):
            core = last_line.strip()
            if core.endswith(".") and not core.endswith("..."):
                core = core[:-1].strip()
            lines[last_idx] = f"\\boxed{{{core}}}"
            return "\n".join(lines)

    return s


def append_boxed_instruction_to_prompt(user_text: str) -> str:
    """Append the standard eval math instruction unless the prompt already asks for `\\boxed{}`."""
    u = str(user_text or "").strip()
    if not u:
        return u
    if "\\boxed{" in u or "put your final answer inside \\boxed" in u.lower():
        return u
    return f"{u}\n\n{MATH_BOXED_INSTRUCTION}"


def _first_nonempty_str(row: dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def parse_sft_row(
    row: dict[str, Any],
    source: str = "",
    *,
    normalize_boxed: bool = False,
) -> SFTExample | None:
    """Parse a raw HuggingFace or local JSONL dataset row into a normalized `SFTExample`.

    Uniformly handles all four Jackrong schemas plus generic OpenAI/ShareGPT & local RFT formats:
      1. `messages` list with `role` + `content` (+ optional `thinking` / `reasoning_content`)
         e.g. `Jackrong/Claude-opus-4.7-TraceInversion-5000x`
      2. Separate prompt / reasoning / answer columns (including `Anwser` typo!)
         e.g. `Jackrong/GPT-OSS-120B-Distilled-Reasoning-math` and `rft_generate.py` JSONL
      3. `input` + `output` with embedded `<think>...</think>`
         e.g. `Jackrong/DeepSeek-V4-Pro-Distilled-200K`, `Jackrong/DeepSeek-V4-Distill-8000x`
      4. `conversations` ShareGPT list (`from`/`role` in `human`/`gpt`, `value`/`content`)
    """
    if not isinstance(row, dict):
        return None

    domain = _first_nonempty_str(row, ("domain", "Category", "category", "subject"))
    example_id = str(row.get("id") or row.get("example_id") or row.get("task_id") or "")
    system_text: str | None = _first_nonempty_str(row, ("system", "system_prompt")) or None

    def _finish(u_txt: str, thinking: str, answer: str) -> SFTExample:
        ans_final = normalize_boxed_answer(answer) if normalize_boxed else answer
        return SFTExample(
            user_text=u_txt,
            thinking_text=thinking,
            answer_text=ans_final,
            system_text=system_text,
            source=source,
            domain=domain,
            example_id=example_id,
        )

    # 1. OpenAI-style `messages` list (e.g. Claude-opus-4.7-TraceInversion-5000x)
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        u_txt = ""
        a_thinking = ""
        a_answer = ""
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").lower().strip()
            content = str(msg.get("content") or "").strip()
            if role == "system" and content and system_text is None:
                system_text = content
            elif role == "user" and not u_txt and content:
                u_txt = content
            elif role in ("assistant", "model") and not (a_thinking or a_answer):
                explicit_think = _first_nonempty_str(
                    msg, ("thinking", "reasoning_content", "reasoning", "thought")
                )
                if explicit_think:
                    a_thinking = strip_think_tags(explicit_think)
                    _, stripped_ans = split_think_and_answer(content)
                    a_answer = stripped_ans if stripped_ans else content
                else:
                    a_thinking, a_answer = split_think_and_answer(content)
        if u_txt and (a_thinking or a_answer):
            return _finish(u_txt, a_thinking, a_answer)

    # 2. Explicit separate input / reasoning / answer columns
    #    (covers GPT-OSS-120B-Distilled-Reasoning-math with 'Anwser', RFT JSONL, DeepSeek-V4)
    user_col = _first_nonempty_str(row, ("input", "Input", "problem", "question", "prompt", "instruction"))
    think_col = _first_nonempty_str(
        row,
        (
            "CoT_Native_Reasoning",
            "inverted_reasoning",
            "reasoning_content",
            "thinking",
            "Reasoning",
            "reasoning",
            "thought",
        ),
    )
    ans_col = _first_nonempty_str(
        row, ("Anwser", "Answer", "output", "response", "answer", "solution", "completion")
    )

    if user_col and (think_col or ans_col):
        if think_col:
            thinking = strip_think_tags(think_col)
            # If answer column itself also wrapped <think>...</think>, take only the final answer
            if "</think>" in ans_col.lower() or "<|content_text|>" in ans_col:
                _, answer = split_think_and_answer(ans_col)
            else:
                answer = ans_col
        else:
            thinking, answer = split_think_and_answer(ans_col)

        if thinking or answer:
            return _finish(user_col, thinking, answer)

    # 3. ShareGPT `conversations` list (`from` / `value`)
    conversations = row.get("conversations")
    if isinstance(conversations, list) and conversations:
        u_txt = ""
        a_thinking = ""
        a_answer = ""
        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("from") or turn.get("role") or "").lower().strip()
            val = str(turn.get("value") or turn.get("content") or "").strip()
            if speaker == "system" and val and system_text is None:
                system_text = val
            elif speaker in ("human", "user") and not u_txt and val:
                u_txt = val
            elif speaker in ("gpt", "assistant", "model") and not (a_thinking or a_answer):
                explicit_think = _first_nonempty_str(
                    turn, ("thinking", "reasoning_content", "reasoning")
                )
                if explicit_think:
                    a_thinking = strip_think_tags(explicit_think)
                    _, stripped_ans = split_think_and_answer(val)
                    a_answer = stripped_ans if stripped_ans else val
                else:
                    a_thinking, a_answer = split_think_and_answer(val)
        if u_txt and (a_thinking or a_answer):
            return _finish(u_txt, a_thinking, a_answer)

    return None


def example_to_sft_datum(
    renderer: Inkling2,
    user_text: str,
    thinking_text: str,
    answer_text: str,
    max_seq_tokens: int = 8192,
    *,
    system_text: str | None = None,
    effort: float | None = 0.25,
    normalize_boxed: bool = True,
    require_boxed: bool = False,
    append_boxed_instruction: bool = True,
    truncate: bool = False,
) -> tinker.Datum | None:
    """Render `(user, thinking, answer)` into a next-token-shifted Inkling2 SFT `tinker.Datum`.

    Uses `Inkling2.render_for_sft` + `training_example_to_tinker_model_input_and_weights`,
    mapping `thinking_text` -> `<|content_thinking|>` and `answer_text` -> `<|content_text|>`
    with loss weight 0.0 on all system/user prompt tokens and 1.0 on assistant thinking+answer
    + stop tokens.

    When `effort is not None`, prepends the exact system message
    `{"role": "system", "content": f"Thinking effort level: {effort:g}"}` (after any custom
    `system_text`) so the SFT prompt prefix matches `Inkling2.render_for_completion_with_effort`
    token-for-token!

    Next-token shift:
      - `model_input = tokens[:-1]`
      - `target_tokens = tokens[1:]`
      - `weights = weights_unshifted[1:]`

    Returns `None` if the example fails `require_boxed`, exceeds `max_seq_tokens` (when
    `truncate=False`), has fewer than 2 tokens, or has zero assistant loss weight.
    """
    user_clean = str(user_text or "").strip()
    thinking_clean = strip_think_tags(thinking_text)
    answer_clean = str(answer_text or "").strip()

    if not user_clean or not (thinking_clean or answer_clean):
        return None

    if normalize_boxed and answer_clean:
        answer_clean = normalize_boxed_answer(answer_clean)

    if require_boxed and not has_boxed_answer(answer_clean):
        return None

    if append_boxed_instruction:
        user_clean = append_boxed_instruction_to_prompt(user_clean)

    messages_dicts: list[dict[str, Any]] = []
    has_effort_sys = False
    if system_text and str(system_text).strip():
        sys_clean = str(system_text).strip()
        messages_dicts.append({"role": "system", "content": sys_clean})
        if "thinking effort level:" in sys_clean.lower():
            has_effort_sys = True
    if effort is not None and not has_effort_sys:
        messages_dicts.append({"role": "system", "content": f"Thinking effort level: {effort:g}"})
    messages_dicts.append({"role": "user", "content": user_clean})

    assistant_dict: dict[str, Any] = {
        "role": "assistant",
        "content": answer_clean,
    }
    if thinking_clean:
        assistant_dict["reasoning_content"] = thinking_clean
    messages_dicts.append(assistant_dict)

    message_list = chat.MessageList.from_openai_chat_dicts(messages_dicts)
    training_examples = renderer.render_for_sft(message_list)
    if not training_examples:
        return None

    model_input_unshifted, weights_unshifted = training_example_to_tinker_model_input_and_weights(
        training_examples[0]
    )
    tokens = model_input_unshifted.to_ints()

    if len(tokens) != len(weights_unshifted):
        raise ValueError(
            f"Token/weight mismatch: {len(tokens)} tokens vs {len(weights_unshifted)} weights"
        )

    if len(tokens) > max_seq_tokens:
        if not truncate:
            return None
        tokens = tokens[:max_seq_tokens]
        weights_unshifted = weights_unshifted[:max_seq_tokens]

    if len(tokens) < 2:
        return None

    input_tokens = tokens[:-1]
    target_tokens = np.asarray(tokens[1:], dtype=np.int64)
    target_weights = np.asarray(weights_unshifted[1:], dtype=np.float32)

    if float(target_weights.sum()) <= 0.0:
        return None

    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": target_tokens,
            "weights": target_weights,
        },
    )


def _format_effort_str(effort: float) -> str:
    """Format effort identically to Strata's chat_template.jinja (`0` for 0.0, else `{effort:g}`)."""
    return "0" if float(effort) == 0.0 else f"{float(effort):g}"


def messages_to_sft_datum(
    renderer: Inkling2,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    effort: float | None = 0.2,
    max_seq_tokens: int = 16384,
    truncate: bool = False,
) -> tinker.Datum | None:
    """Render a full single- or multi-turn OpenAI chat trajectory (with optional tools & tool_calls)
    into a next-token-shifted Inkling2 SFT `tinker.Datum`.

    - Injects `Thinking effort level: ...` right after leading system messages if not already present,
      matching `Inkling2.render_for_completion_with_effort` and Strata's `chat_template.jinja`.
    - Masks all system, user, and tool-observation tokens to weight 0.0 and weights all assistant
      thinking + text + native tool-call tokens at 1.0.
    """
    if not messages:
        return None

    clean_msgs: list[dict[str, Any]] = []
    has_effort_sys = False
    for m in messages:
        if not isinstance(m, dict):
            continue
        mc = dict(m)
        role = str(mc.get("role", "")).strip()
        if role == "system" and "thinking effort level:" in str(mc.get("content", "")).lower():
            has_effort_sys = True
        if role == "assistant" and isinstance(mc.get("reasoning_content"), str):
            mc["reasoning_content"] = strip_think_tags(mc["reasoning_content"])
            if not mc["reasoning_content"]:
                mc.pop("reasoning_content", None)
        clean_msgs.append(mc)

    if not clean_msgs:
        return None

    if effort is not None and not has_effort_sys:
        insert_idx = 0
        while insert_idx < len(clean_msgs) and clean_msgs[insert_idx].get("role") == "system":
            insert_idx += 1
        clean_msgs.insert(
            insert_idx,
            {"role": "system", "content": f"Thinking effort level: {_format_effort_str(effort)}"},
        )

    try:
        message_list = (
            chat.MessageList.from_openai_chat_dicts(clean_msgs, tools=list(tools))
            if tools
            else chat.MessageList.from_openai_chat_dicts(clean_msgs)
        )
        training_examples = renderer.render_for_sft(message_list)
    except Exception:
        return None

    if not training_examples:
        return None

    model_input_unshifted, weights_unshifted = training_example_to_tinker_model_input_and_weights(
        training_examples[0]
    )
    tokens = model_input_unshifted.to_ints()
    if len(tokens) != len(weights_unshifted):
        return None

    if len(tokens) > max_seq_tokens:
        if not truncate:
            return None
        tokens = tokens[:max_seq_tokens]
        weights_unshifted = weights_unshifted[:max_seq_tokens]

    if len(tokens) < 2:
        return None

    input_tokens = tokens[:-1]
    target_tokens = np.asarray(tokens[1:], dtype=np.int64)
    target_weights = np.asarray(weights_unshifted[1:], dtype=np.float32)

    if float(target_weights.sum()) <= 0.0:
        return None

    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": target_tokens,
            "weights": target_weights,
        },
    )


def resolve_dataset_specs(
    datasets: Sequence[str | dict[str, Any] | DatasetSpec] | None = None,
    dataset: str | None = None,
    dataset_config: str | None = None,
    split: str = "train",
    domain_filter: Sequence[str] | None = None,
) -> list[DatasetSpec]:
    """Resolve CLI/YAML dataset specifications into a list of `DatasetSpec` objects.

    Supports:
      - Preset aliases (e.g. `deepseek_v4_pro_math`)
      - HF repos (`repo`, `repo::config::split::weight`)
      - Local JSONL / JSON files (`local:/path/to/rft.jsonl` or `local:/path/to/rft.jsonl::::weight`)
      - Dict specs (`{"repo": ..., "config": ..., "weight": ...}`)
    """
    default_domains = tuple(d.lower() for d in domain_filter) if domain_filter else None

    if not datasets:
        if not dataset:
            raise ValueError("Must provide either `datasets` or `dataset`.")
        raw_items: list[str | dict[str, Any] | DatasetSpec] = [dataset]
    else:
        raw_items = list(datasets)

    specs: list[DatasetSpec] = []
    for item in raw_items:
        if isinstance(item, DatasetSpec):
            specs.append(item)
            continue

        if isinstance(item, dict):
            repo_or_alias = str(item.get("repo") or item.get("name") or item.get("dataset") or "").strip()
            if not repo_or_alias:
                raise ValueError(f"Dataset dict spec missing 'repo': {item}")
            base = DATASET_PRESETS.get(repo_or_alias)
            repo = base.repo if base else repo_or_alias
            cfg = item.get("config", base.config if base else None)
            sp = str(item.get("split", base.split if base else split))
            wt = float(item.get("weight", 1.0))
            dom = item.get("domain_filter")
            dom_tuple = (
                tuple(str(d).lower() for d in dom)
                if dom is not None
                else default_domains
            )
            specs.append(
                DatasetSpec(
                    repo=repo,
                    config=str(cfg) if cfg else None,
                    split=sp,
                    weight=wt,
                    domain_filter=dom_tuple,
                    normalize_boxed=item.get(
                        "normalize_boxed", base.normalize_boxed if base else None
                    ),
                    append_boxed_instruction=item.get(
                        "append_boxed_instruction",
                        base.append_boxed_instruction if base else None,
                    ),
                )
            )
            continue

        raw_str = str(item).strip()
        if raw_str in DATASET_PRESETS:
            base = DATASET_PRESETS[raw_str]
            specs.append(
                DatasetSpec(
                    repo=base.repo,
                    config=dataset_config if (not datasets and dataset_config) else base.config,
                    split=split if not datasets else base.split,
                    weight=base.weight,
                    domain_filter=default_domains,
                    normalize_boxed=base.normalize_boxed,
                    append_boxed_instruction=base.append_boxed_instruction,
                )
            )
            continue

        # Parse `repo::config::split::weight` (preserves `local:/path/to/file.jsonl` in parts[0])
        parts = raw_str.split("::")
        repo = parts[0].strip()
        cfg = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
        sp = parts[2].strip() if len(parts) > 2 and parts[2].strip() else split
        wt = float(parts[3]) if len(parts) > 3 and parts[3].strip() else 1.0
        if cfg is None and not datasets and dataset_config and not repo.startswith("local:"):
            cfg = dataset_config
        specs.append(
            DatasetSpec(
                repo=repo,
                config=cfg,
                split=sp,
                weight=wt,
                domain_filter=default_domains,
            )
        )

    return specs


def _stream_local_dataset(
    spec: DatasetSpec,
    *,
    seed: int,
    shuffle: bool,
) -> Iterable[dict[str, Any]]:
    """Load a local `.jsonl` or `.json` file specified via `local:/path/to/file.jsonl`."""
    raw_path = spec.repo[len("local:") :].strip() if spec.repo.startswith("local:") else spec.repo
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Local SFT dataset file not found: {path}")

    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            rows = [r for r in loaded if isinstance(r, dict)]
        elif isinstance(loaded, dict):
            rows = [loaded]
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)

    if shuffle and len(rows) > 1:
        rng = random.Random(seed)
        rng.shuffle(rows)
    return iter(rows)


def _stream_hf_dataset(
    spec: DatasetSpec,
    *,
    seed: int,
    shuffle: bool,
    shuffle_buffer: int,
) -> Iterable[dict[str, Any]]:
    """Open a HuggingFace dataset in streaming mode (or local JSONL if prefixed with `local:`)."""
    if spec.repo.startswith("local:"):
        return _stream_local_dataset(spec, seed=seed, shuffle=shuffle)

    from datasets import load_dataset

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or None
    kwargs: dict[str, Any] = {
        "split": spec.split,
        "streaming": True,
    }
    if hf_token:
        kwargs["token"] = hf_token

    if spec.config:
        ds = load_dataset(spec.repo, spec.config, **kwargs)
    else:
        ds = load_dataset(spec.repo, **kwargs)

    if shuffle:
        ds = ds.shuffle(seed=seed, buffer_size=max(16, shuffle_buffer))
    return ds


def load_sft_datums(
    specs: Sequence[DatasetSpec],
    renderer: Inkling2,
    *,
    max_examples: int | None = 2000,
    max_seq_tokens: int = 8192,
    require_thinking: bool = True,
    require_answer: bool = True,
    min_thinking_chars: int = 100,
    max_thinking_chars: int | None = None,
    min_answer_chars: int = 1,
    effort: float | None = 0.25,
    normalize_boxed: bool = True,
    require_boxed: bool = False,
    append_boxed_instruction: bool = True,
    truncate: bool = False,
    seed: int = 42,
    shuffle: bool = True,
    shuffle_buffer: int = 512,
    max_scan_per_source: int | None = None,
    system_prompt: str | None = None,
    row_iter_factory: Any | None = None,
) -> tuple[list[PreparedSFTExample], SFTLoadStats]:
    """Stream, filter, normalize, render, and deterministically shuffle SFT Datums.

    Args:
        specs: Sequence of `DatasetSpec` sources (supports weighted mixtures & `local:` JSONL).
        renderer: `Inkling2` renderer instance.
        max_examples: Total cap of accepted examples across all sources (`None` or `<=0` = unlimited).
        max_seq_tokens: Maximum sequence length in tokens (including prompt + thinking + answer).
        require_thinking: Drop examples with thinking shorter than `min_thinking_chars`.
        require_answer: Drop examples with empty/missing final answer.
        min_thinking_chars: Minimum character count for thinking trace when `require_thinking=True` (default 100).
        max_thinking_chars: Optional maximum character count for thinking trace (e.g. 24000).
        min_answer_chars: Minimum character count for final answer when `require_answer=True`.
        effort: Inkling2 thinking effort conditioning (`Thinking effort level: {effort:g}`); `None` disables.
        normalize_boxed: Convert bare/delimited unboxed math answers into `\\boxed{...}`.
        require_boxed: Skip examples whose final answer still has no extractable `\\boxed{...}`.
        append_boxed_instruction: Append eval math instruction to prompts lacking `\\boxed{}`.
        truncate: If False (default), drop sequences exceeding `max_seq_tokens`; if True, truncate.
        seed: Deterministic seed for HF/local stream shuffling and final mixture shuffle.
        shuffle: Whether to shuffle streaming shards/rows and final dataset.
        shuffle_buffer: Buffer size for HF `IterableDataset.shuffle`.
        max_scan_per_source: Optional hard cap on raw rows scanned per dataset source.
        system_prompt: Optional override/default system prompt prepended to examples lacking one.
        row_iter_factory: Optional callable `(spec, idx) -> Iterable[dict]` for offline unit testing.
    """
    if not specs:
        raise ValueError("At least one DatasetSpec is required.")

    effective_max = max_examples if (max_examples is not None and max_examples > 0) else None
    total_weight = sum(max(0.0, s.weight) for s in specs)
    if total_weight <= 0.0:
        raise ValueError("Sum of dataset weights must be positive.")

    # Compute per-source target quotas when `max_examples` is set
    quotas: list[int | None] = []
    if effective_max is None:
        quotas = [None] * len(specs)
    else:
        allocated = 0
        for idx, spec in enumerate(specs):
            if idx == len(specs) - 1:
                q = max(1, effective_max - allocated)
            else:
                q = max(1, int(round(effective_max * (spec.weight / total_weight))))
                allocated += q
            quotas.append(q)

    # Conservative fast char-length pre-filter before calling tokenizer (~8 chars/token upper bound)
    fast_char_cap = None if truncate else max_seq_tokens * 8

    stats = SFTLoadStats()
    prepared: list[PreparedSFTExample] = []

    for src_idx, (spec, quota) in enumerate(zip(specs, quotas, strict=True)):
        source_label = f"{spec.repo}:{spec.config}" if spec.config else spec.repo
        stats.per_source_kept.setdefault(source_label, 0)

        if row_iter_factory is not None:
            row_iter = row_iter_factory(spec, src_idx)
        else:
            row_iter = _stream_hf_dataset(
                spec,
                seed=seed + src_idx * 1009,
                shuffle=shuffle,
                shuffle_buffer=shuffle_buffer,
            )

        src_scanned = 0
        src_kept = 0
        for row in row_iter:
            if quota is not None and src_kept >= quota:
                break
            if max_scan_per_source is not None and src_scanned >= max_scan_per_source:
                break
            src_scanned += 1
            stats.scanned += 1

            # Fast path for native multi-turn / tool-calling / explicit-effort trajectories (Phase 3 RFT & SWE)
            raw_msgs = row.get("messages") if isinstance(row, dict) else None
            if isinstance(raw_msgs, list) and (
                row.get("tools")
                or any(
                    isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls"))
                    for m in raw_msgs
                )
                or ("effort" in row and row.get("effort") is not None)
            ):
                row_effort = float(row["effort"]) if row.get("effort") is not None else effort
                datum = messages_to_sft_datum(
                    renderer=renderer,
                    messages=raw_msgs,
                    tools=row.get("tools"),
                    effort=row_effort,
                    max_seq_tokens=max_seq_tokens,
                    truncate=truncate,
                )
                if datum is None:
                    stats.skipped_too_long += 1
                    continue
                weights_arr = datum.loss_fn_inputs["weights"].to_numpy()
                prepared.append(
                    PreparedSFTExample(
                        datum=datum,
                        total_tokens=datum.model_input.length + 1,
                        assistant_tokens=int(np.count_nonzero(weights_arr > 0.0)),
                        source=source_label,
                        domain=str(row.get("domain") or "agentic"),
                        example_id=str(row.get("task_id") or row.get("id") or f"{source_label}:{src_scanned}"),
                    )
                )
                src_kept += 1
                stats.kept += 1
                stats.per_source_kept[source_label] = src_kept
                continue

            ex = parse_sft_row(row, source=source_label, normalize_boxed=False)
            if ex is None:
                stats.skipped_parse += 1
                continue

            if spec.domain_filter:
                if ex.domain.lower() not in spec.domain_filter:
                    stats.skipped_domain += 1
                    continue

            if require_thinking and len(ex.thinking_text) < min_thinking_chars:
                stats.skipped_empty_thinking += 1
                continue

            if (
                max_thinking_chars is not None
                and max_thinking_chars > 0
                and len(ex.thinking_text) > max_thinking_chars
            ):
                stats.skipped_thinking_too_long += 1
                continue

            if require_answer and len(ex.answer_text) < min_answer_chars:
                stats.skipped_empty_answer += 1
                continue

            eff_normalize_boxed = (
                normalize_boxed if spec.normalize_boxed is None else spec.normalize_boxed
            )
            eff_append_boxed = (
                append_boxed_instruction
                if spec.append_boxed_instruction is None
                else spec.append_boxed_instruction
            )
            eff_require_boxed = require_boxed and (spec.normalize_boxed is not False)

            answer_clean = (
                normalize_boxed_answer(ex.answer_text) if eff_normalize_boxed else ex.answer_text
            )
            if eff_require_boxed and not has_boxed_answer(answer_clean):
                stats.skipped_no_boxed += 1
                continue

            if fast_char_cap is not None:
                total_chars = (
                    len(ex.user_text)
                    + len(ex.thinking_text)
                    + len(answer_clean)
                    + len(ex.system_text or system_prompt or "")
                )
                if total_chars > fast_char_cap:
                    stats.skipped_too_long += 1
                    continue

            datum = example_to_sft_datum(
                renderer=renderer,
                user_text=ex.user_text,
                thinking_text=ex.thinking_text,
                answer_text=answer_clean,
                max_seq_tokens=max_seq_tokens,
                system_text=ex.system_text or system_prompt,
                effort=effort,
                normalize_boxed=False,  # already normalized above
                require_boxed=False,    # already checked above
                append_boxed_instruction=eff_append_boxed,
                truncate=truncate,
            )
            if datum is None:
                stats.skipped_too_long += 1
                continue

            weights_arr = datum.loss_fn_inputs["weights"].to_numpy()
            prepared.append(
                PreparedSFTExample(
                    datum=datum,
                    total_tokens=datum.model_input.length + 1,
                    assistant_tokens=int(np.count_nonzero(weights_arr > 0.0)),
                    source=source_label,
                    domain=ex.domain,
                    example_id=ex.example_id,
                )
            )
            src_kept += 1
            stats.kept += 1
            stats.per_source_kept[source_label] = src_kept

    if shuffle and len(prepared) > 1:
        rng = random.Random(seed)
        rng.shuffle(prepared)

    if effective_max is not None and len(prepared) > effective_max:
        prepared = prepared[:effective_max]
        stats.kept = len(prepared)

    return prepared, stats

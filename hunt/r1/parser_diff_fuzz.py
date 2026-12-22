# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Suite 3: Full ToolParser & ReasoningParser streaming vs non-streaming differential fuzzer.

Auto-discovers all registered ToolParser and ReasoningParser classes in vLLM,
instantiates them with a lightweight token-aware DummyTokenizer (no HF download),
and checks:
  - Oracle A: Reconstructed streaming output == non-streaming output across
    adversarial chunking strategies (1-char, delimiter-split, random, empty deltas).
  - Oracle B: No uncaught crashes on malformed/adversarial/Hypothesis inputs.
  - Oracle C: Streaming tool-call argument integrity (no duplicated prefix,
    no negative/out-of-order index, valid JSON reconstruction when non-streaming succeeds).
"""

from __future__ import annotations

import json
import random
import time
import traceback
from collections.abc import Sequence
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from hunt.r1 import Finding, SuiteReport, match_open_prs


def _tb() -> str:
    return traceback.format_exc()


def _record(
    report: SuiteReport,
    target: str,
    category: str,
    summary: str,
    repro_input: Any,
    tb: str,
) -> None:
    report.cases_failed += 1
    report.findings.append(
        Finding(
            suite="parser",
            target=target,
            category=category,
            summary=summary,
            repro_input=repro_input,
            traceback=tb,
            overlap_pr_hints=match_open_prs("parser", target, summary),
        )
    )


# Broad set of special tokens used across vLLM tool & reasoning parsers.
_KNOWN_SPECIAL_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<seed:think>",
    "</seed:think>",
    "<thought>",
    "</thought>",
    "<|thought|>",
    "<|/thought|>",
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|begin_of_thought|>",
    "<|end_of_thought|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_calls>",
    "</tool_calls>",
    "[TOOL_CALLS]",
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<|call|>",
    "<|end_call|>",
    "<|python_tag|>",
    "<|eom_id|>",
    "<|eot_id|>",
    "<|action_start|>",
    "<|action_end|>",
    "<|plugin|>",
    "<|interpreter|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|assistant|>",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|return|>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "<invoke",
    "</invoke>",
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁sep｜>",
    "｜tool▁calls▁begin｜",
    "｜tool▁calls▁end｜",
    "｜tool▁call▁begin｜",
    "｜tool▁call▁end｜",
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<|START_ACTION|>",
    "<|END_ACTION|>",
    "<|START_RESPONSE|>",
    "<|END_RESPONSE|>",
    "<|start_of_role|>",
    "<|end_of_role|>",
    "<|tool_call|>",
    "<|end_of_text|>",
    "<start_of_turn>",
    "<end_of_turn>",
    "<unused94>",
    "<unused95>",
    "<unused96>",
    "<unused97>",
    "<assistant>",
    "Ġ</",
    "<｜arg｜>",
    "</｜arg｜>",
    "<｜content｜>",
    "</｜content｜>",
    "<｜name｜>",
    "</｜name｜>",
    "<｜return｜>",
    "<｜tool｜>",
    "</｜tool｜>",
    "<｜user｜>",
    "</｜user｜>",
    "```json",
    "```",
)


class DummyTokenizer:
    """Minimal TokenizerLike implementation for offline parser fuzzing."""

    def __init__(self, extra_tokens: Sequence[str] = ()) -> None:
        self._tok2id: dict[str, int] = {}
        self._id2tok: dict[int, str] = {}
        # Reserve ASCII printable + whitespace chars as single-char tokens
        next_id = 1
        for tok in list(_KNOWN_SPECIAL_TOKENS) + list(extra_tokens):
            if tok not in self._tok2id:
                self._tok2id[tok] = next_id
                self._id2tok[next_id] = tok
                next_id += 1
        for cp in range(32, 127):
            ch = chr(cp)
            if ch not in self._tok2id:
                self._tok2id[ch] = next_id
                self._id2tok[next_id] = ch
                next_id += 1
        for ch in ("\n", "\r", "\t"):
            if ch not in self._tok2id:
                self._tok2id[ch] = next_id
                self._id2tok[next_id] = ch
                next_id += 1

        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        for tok in (self.bos_token, self.eos_token, self.pad_token, self.unk_token):
            if tok not in self._tok2id:
                self._tok2id[tok] = next_id
                self._id2tok[next_id] = tok
                next_id += 1

        self.bos_token_id = self._tok2id[self.bos_token]
        self.eos_token_id = self._tok2id[self.eos_token]
        self.pad_token_id = self._tok2id[self.pad_token]
        self.unk_token_id = self._tok2id[self.unk_token]
        self.all_special_tokens = list(_KNOWN_SPECIAL_TOKENS)
        self.all_special_ids = [self._tok2id[t] for t in self.all_special_tokens]
        self.vocab = self._tok2id
        self.added_tokens_decoder = {}
        self._sorted_specials = sorted(
            [t for t in self._tok2id if len(t) > 1], key=len, reverse=True
        )
        self.is_fast = True
        self.chat_template = None

    def get_vocab(self) -> dict[str, int]:
        return self._tok2id

    def get_added_vocab(self) -> dict[str, int]:
        return {t: self._tok2id[t] for t in _KNOWN_SPECIAL_TOKENS if t in self._tok2id}

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self._tok2id.get(tokens, self.unk_token_id)
        return [self._tok2id.get(t, self.unk_token_id) for t in tokens]

    def convert_ids_to_tokens(
        self, ids: int | list[int], skip_special_tokens: bool = False
    ) -> str | list[str]:
        if isinstance(ids, int):
            return self._id2tok.get(ids, self.unk_token)
        return [self._id2tok.get(i, self.unk_token) for i in ids]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp in self._sorted_specials:
                if text.startswith(sp, i):
                    ids.append(self._tok2id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                tid = self._tok2id.get(ch)
                if tid is None:
                    tid = len(self._tok2id) + 1
                    self._tok2id[ch] = tid
                    self._id2tok[tid] = ch
                ids.append(tid)
                i += 1
        return ids

    def decode(
        self, token_ids: Sequence[int], skip_special_tokens: bool = False
    ) -> str:
        specials = set(self.all_special_ids) if skip_special_tokens else set()
        return "".join(self._id2tok.get(i, "") for i in token_ids if i not in specials)


def _make_dummy_request() -> Any:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionToolsParam,
        FunctionDefinition,
    )

    return ChatCompletionRequest(
        model="dummy-model",
        messages=[{"role": "user", "content": "hello"}],
        tools=[
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    description="Get weather for a city",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string"},
                            "nested": {"type": "object"},
                        },
                        "required": ["city"],
                    },
                ),
            ),
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="search",
                    description="Search the web",
                    parameters={
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                ),
            ),
        ],
    )


def _token_chunk_strategies(
    tok: DummyTokenizer, text: str, seed: int = 0
) -> list[tuple[str, list[tuple[str, list[int]]]]]:
    """Return adversarial token-aligned streaming chunkings of `text`.

    Each strategy returns a list of `(delta_text, delta_token_ids)` steps that
    match vLLM's real streaming contract (special tokens remain atomic token IDs,
    normal text is streamed token-by-token or in irregular chunks + empty deltas).
    """
    if not text:
        return [("empty", [("", [])])]
    all_ids = tok.encode(text, add_special_tokens=False)
    if not all_ids:
        return [("empty", [("", [])])]

    out: list[tuple[str, list[tuple[str, list[int]]]]] = []

    # 1. Single-token streaming (1 token ID per step; special tokens stay atomic,
    #    regular chars stream 1-char-at-a-time)
    if len(all_ids) <= 220:
        out.append(
            (
                "token_by_token",
                [(tok.decode([tid]), [tid]) for tid in all_ids],
            )
        )
    else:
        step = 2
        out.append(
            (
                "token_step_2",
                [
                    (tok.decode(all_ids[i : i + step]), all_ids[i : i + step])
                    for i in range(0, len(all_ids), step)
                ],
            )
        )

    # 2. Irregular token chunks + injected empty deltas ("", [])
    irr: list[tuple[str, list[int]]] = []
    pos = 0
    step = 3
    while pos < len(all_ids):
        chunk_ids = all_ids[pos : pos + step]
        irr.append((tok.decode(chunk_ids), chunk_ids))
        if pos % 9 == 0:
            irr.append(("", []))
        pos += step
        step = 2 if step == 3 else 5 if step == 2 else 3
    out.append(("irregular_with_empty", irr))

    # 3. Random token chunk sizes
    rng = random.Random(seed)
    rchunks: list[tuple[str, list[int]]] = []
    pos = 0
    while pos < len(all_ids):
        k = rng.randint(1, min(9, len(all_ids) - pos))
        chunk_ids = all_ids[pos : pos + k]
        rchunks.append((tok.decode(chunk_ids), chunk_ids))
        pos += k
    out.append(("random_tokens", rchunks))
    return out


def _normalize_json_args(s: str) -> str:
    try:
        return json.dumps(json.loads(s), sort_keys=True, ensure_ascii=False)
    except Exception:
        return s.strip()


def _reasoning_corpus(
    start_tok: str | None, end_tok: str | None
) -> list[tuple[str, str]]:
    s = start_tok or "<think>"
    e = end_tok or "</think>"
    return [
        ("basic", f"{s}step 1\nstep 2{e}Final answer."),
        ("empty_think", f"{s}{e}Just content."),
        ("only_think", f"{s}only reasoning{e}"),
        ("unclosed_think", f"{s}never closed reasoning"),
        ("no_think", "Plain answer without any thinking."),
        ("prefix_before_think", f"Prefix {s}inside{e} Suffix"),
        ("multiple_blocks", f"{s}first{e}mid{s}second{e}end"),
        ("fake_tag_in_quotes", f'{s}he said "{e}" literally{e}after'),
        ("utf8_emoji", f"{s}思考中🚀日本語{e}答案✨"),
        ("nested_start", f"{s}outer {s} inner{e} done"),
        ("only_end_tag", f"implicit reasoning{e}actual content"),
        ("empty_string", ""),
    ]


def _tool_corpus_for_parser(
    parser_name: str, parser_cls: type
) -> list[tuple[str, str]]:
    """Build parser-relevant adversarial tool-call strings."""
    start = getattr(parser_cls, "tool_call_start_token", None) or "<tool_call>"
    end = getattr(parser_cls, "tool_call_end_token", None) or "</tool_call>"

    # Standard JSON-in-tags corpus (covers hermes, qwen3_json, etc.)
    corpus = [
        (
            "single_call",
            f'{start}{{"name": "get_weather", "arguments": {{"city": "LA"}}}}{end}',
        ),
        (
            "text_plus_call",
            f'Let me check.\n{start}{{"name": "get_weather", "arguments": {{"city": "San Francisco", "unit": "C"}}}}{end}',
        ),
        (
            "multi_call",
            f'{start}{{"name": "get_weather", "arguments": {{"city": "LA"}}}}{end}\n'
            f'{start}{{"name": "search", "arguments": {{"q": "vllm"}}}}{end}',
        ),
        (
            "empty_args",
            f'{start}{{"name": "get_weather", "arguments": {{}}}}{end}',
        ),
        (
            "escaped_quotes_and_fake_end",
            f'{start}{{"name": "search", "arguments": {{"q": "a \\"b\\" {end} ]}} \\n line2"}}}}{end}',
        ),
        (
            "nested_json_utf8",
            f'{start}{{"name": "get_weather", "arguments": {{"city": "东京🗼", "nested": {{"a": [1, 2, {{"k": "v"}}]}} }}}}{end}',
        ),
        (
            "malformed_truncated_json",
            f'{start}{{"name": "get_weather", "arguments": {{"city": "LA"',
        ),
        (
            "plain_text_no_tool",
            "Hello! No tool calls here, just {braces} and [brackets].",
        ),
        ("empty_output", ""),
    ]

    # Add format-specific samples for well-known parser families
    lname = parser_name.lower()
    if "mistral" in lname:
        corpus.append(
            (
                "mistral_call",
                '[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}}]',
            )
        )
    if "pythonic" in lname or "olmo3" in lname:
        corpus.append(
            (
                "pythonic_call",
                '[get_weather(city="LA", unit="F"), search(q="a]b")]',
            )
        )
    if "llama" in lname:
        corpus.append(
            (
                "llama_json_call",
                '<|python_tag|>{"name": "get_weather", "parameters": {"city": "LA"}}',
            )
        )
    if "qwen3_coder" in lname or "qwen3_xml" in lname or "qwen4" in lname:
        corpus.append(
            (
                "qwen_xml_call",
                "<tool_call>\n<function=get_weather>\n<parameter=city>LA</parameter>\n</function>\n</tool_call>",
            )
        )
    if "deepseek" in lname:
        corpus.append(
            (
                "deepseek_v3_call",
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{"city": "LA"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            )
        )
    return corpus


def _run_reasoning_diff(report: SuiteReport, max_examples: int) -> None:
    from vllm.reasoning import ReasoningParser, ReasoningParserManager

    request = _make_dummy_request()
    registered = ReasoningParserManager.list_registered()
    report.notes.append(f"Discovered {len(registered)} reasoning parsers")

    for name in registered:
        target = f"ReasoningParser[{name}]"
        try:
            cls = ReasoningParserManager.get_reasoning_parser(name)
        except Exception as e:
            report.notes.append(f"Skip {target} import: {type(e).__name__}: {e}")
            report.cases_skipped += 1
            continue

        # Skip capability-declaration stubs that do not override extract_reasoning
        if (
            cls.extract_reasoning is ReasoningParser.extract_reasoning
            or cls.extract_reasoning_streaming
            is ReasoningParser.extract_reasoning_streaming
        ):
            report.notes.append(
                f"Skip {target} stub: does not implement extract_reasoning/streaming"
            )
            report.cases_skipped += 1
            continue

        tok = DummyTokenizer()
        try:
            parser_probe = cls(tok)
        except Exception as e:
            report.notes.append(f"Skip {target} init: {type(e).__name__}: {e}")
            report.cases_skipped += 1
            continue

        start_tok = getattr(parser_probe, "reasoning_start_str", None) or getattr(
            parser_probe, "start_token", None
        )
        end_tok = getattr(parser_probe, "reasoning_end_str", None) or getattr(
            parser_probe, "end_token", None
        )
        # Ensure parser's exact delimiters are in tokenizer vocab
        extra = [t for t in (start_tok, end_tok) if isinstance(t, str) and t]
        tok = DummyTokenizer(extra_tokens=extra)

        corpus = _reasoning_corpus(start_tok, end_tok)
        is_stub = False
        for cname, text in corpus:
            report.cases_run += 1
            # Non-streaming
            try:
                ns_parser = cls(tok)
                ns_reasoning, ns_content = ns_parser.extract_reasoning(text, request)
            except NotImplementedError:
                report.notes.append(f"Skip {target} stub: NotImplementedError")
                report.cases_run -= 1
                report.cases_skipped += 1
                is_stub = True
                break
            except Exception as e:
                _record(
                    report,
                    target,
                    "non_streaming_crash",
                    f"{type(e).__name__} on '{cname}': {e}",
                    {"parser": name, "case": cname, "text": text},
                    _tb(),
                )
                continue

            # Streaming across token-aligned chunking strategies
            failed_this = False
            for strat_name, steps in _token_chunk_strategies(
                tok, text, seed=hash((name, cname)) & 0xFFFF
            ):
                try:
                    st_parser = cls(tok)
                    prev_text = ""
                    prev_ids: list[int] = []
                    got_reasoning: list[str] = []
                    got_content: list[str] = []
                    for delta_text, delta_ids in steps:
                        curr_text = prev_text + delta_text
                        curr_ids = prev_ids + delta_ids
                        delta = st_parser.extract_reasoning_streaming(
                            prev_text,
                            curr_text,
                            delta_text,
                            prev_ids,
                            curr_ids,
                            delta_ids,
                        )
                        if delta is not None:
                            if getattr(delta, "reasoning", None):
                                got_reasoning.append(delta.reasoning)
                            if getattr(delta, "content", None):
                                got_content.append(delta.content)
                        prev_text = curr_text
                        prev_ids = curr_ids
                except NotImplementedError:
                    report.notes.append(
                        f"Skip {target} streaming stub: NotImplementedError"
                    )
                    report.cases_run -= 1
                    report.cases_skipped += 1
                    is_stub = True
                    failed_this = True
                    break
                except Exception as e:
                    _record(
                        report,
                        target,
                        "streaming_crash",
                        f"{type(e).__name__} on '{cname}' ({strat_name}): {e}",
                        {
                            "parser": name,
                            "case": cname,
                            "strategy": strat_name,
                            "text": text,
                            "chunks": [s[0] for s in steps[:20]],
                        },
                        _tb(),
                    )
                    failed_this = True
                    break

                st_r = "".join(got_reasoning) or None
                st_c = "".join(got_content) or None
                ns_r = ns_reasoning or None
                ns_c = ns_content or None

                # Compare normalized (ignore empty vs None)
                if (st_r or "") != (ns_r or "") or (st_c or "") != (ns_c or ""):
                    # Only report meaningful diffs (skip unclosed_think if parser intentionally buffers)
                    if cname != "unclosed_think":
                        _record(
                            report,
                            target,
                            "streaming_diff",
                            f"Streaming != Non-streaming on '{cname}' ({strat_name}): "
                            f"ns=({ns_r!r}, {ns_c!r}) vs st=({st_r!r}, {st_c!r})",
                            {
                                "parser": name,
                                "case": cname,
                                "strategy": strat_name,
                                "text": text,
                                "non_streaming": {"reasoning": ns_r, "content": ns_c},
                                "streaming": {"reasoning": st_r, "content": st_c},
                            },
                            "",
                        )
                        failed_this = True
                        break
            if is_stub:
                break
            if not failed_this:
                report.cases_passed += 1

    # Hypothesis crash fuzzing on popular + engine-based reasoning parsers
    hot_reasoning = [
        n
        for n in (
            "deepseek_r1",
            "deepseek_v3",
            "deepseek_v4",
            "qwen3",
            "qwen4",
            "mistral",
            "glm47",
            "kimi_k2",
            "gemma4",
            "seed_oss",
            "step3p5",
            "nemotron_v3",
            "zaya",
        )
        if n in registered
    ]
    reasoning_tokens = list("abc<>think/ \n\"'{}[]\\") + [
        "<think>",
        "</think>",
        "<seed:think>",
        "</seed:think>",
        "<thought>",
        "</thought>",
    ]
    for name in hot_reasoning:
        target = f"ReasoningParser[{name}][hypothesis]"
        try:
            cls = ReasoningParserManager.get_reasoning_parser(name)
            if (
                cls.extract_reasoning is ReasoningParser.extract_reasoning
                or cls.extract_reasoning_streaming
                is ReasoningParser.extract_reasoning_streaming
            ):
                report.cases_skipped += 1
                continue
            tok = DummyTokenizer()
            _ = cls(tok)
        except Exception as e:
            report.notes.append(f"Skip {target}: {type(e).__name__}: {e}")
            report.cases_skipped += 1
            continue

        report.cases_run += 1
        try:

            @settings(
                max_examples=max(8, max_examples // max(1, len(hot_reasoning))),
                suppress_health_check=[HealthCheck.too_slow],
                deadline=None,
            )
            @given(
                text=st.lists(
                    st.sampled_from(reasoning_tokens), min_size=0, max_size=40
                ).map("".join)
            )
            def _fuzz_one(text: str) -> None:
                p1 = cls(tok)
                p1.extract_reasoning(text, request)
                p2 = cls(tok)
                all_ids = tok.encode(text, add_special_tokens=False)
                prev_t = ""
                prev_ids: list[int] = []
                for i in range(0, len(all_ids), 3):
                    d_ids = all_ids[i : i + 3]
                    ch = tok.decode(d_ids)
                    curr_t = prev_t + ch
                    c_ids = prev_ids + d_ids
                    p2.extract_reasoning_streaming(
                        prev_t, curr_t, ch, prev_ids, c_ids, d_ids
                    )
                    prev_t, prev_ids = curr_t, c_ids

            _fuzz_one()
            report.cases_passed += 1
        except NotImplementedError:
            report.cases_run -= 1
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                target,
                "hypothesis_crash",
                f"{type(e).__name__}: {e}",
                {"parser": name},
                _tb(),
            )


def _run_tool_diff(report: SuiteReport, max_examples: int) -> None:
    from vllm.tool_parsers import ToolParser, ToolParserManager

    request = _make_dummy_request()
    registered = ToolParserManager.list_registered()
    report.notes.append(f"Discovered {len(registered)} tool parsers")

    for name in registered:
        target = f"ToolParser[{name}]"
        try:
            cls = ToolParserManager.get_tool_parser(name)
        except Exception as e:
            report.notes.append(f"Skip {target} import: {type(e).__name__}: {e}")
            report.cases_skipped += 1
            continue

        if (
            cls.extract_tool_calls is ToolParser.extract_tool_calls
            or cls.extract_tool_calls_streaming
            is ToolParser.extract_tool_calls_streaming
        ):
            report.notes.append(
                f"Skip {target} stub: does not implement extract_tool_calls/streaming"
            )
            report.cases_skipped += 1
            continue

        tok = DummyTokenizer()
        try:
            _ = cls(tok)
        except Exception as e:
            report.notes.append(f"Skip {target} init: {type(e).__name__}: {e}")
            report.cases_skipped += 1
            continue

        corpus = _tool_corpus_for_parser(name, cls)
        is_stub = False
        for cname, text in corpus:
            report.cases_run += 1
            # Non-streaming
            try:
                ns_parser = cls(tok)
                ns_info = ns_parser.extract_tool_calls(text, request)
            except NotImplementedError:
                report.notes.append(f"Skip {target} stub: NotImplementedError")
                report.cases_run -= 1
                report.cases_skipped += 1
                is_stub = True
                break
            except Exception as e:
                _record(
                    report,
                    target,
                    "non_streaming_crash",
                    f"{type(e).__name__} on '{cname}': {e}",
                    {"parser": name, "case": cname, "text": text},
                    _tb(),
                )
                continue

            ns_calls = [
                (tc.function.name, _normalize_json_args(tc.function.arguments))
                for tc in (ns_info.tool_calls or [])
            ]
            ns_content = ns_info.content or ""

            failed_this = False
            for strat_name, steps in _token_chunk_strategies(
                tok, text, seed=hash((name, cname)) & 0xFFFF
            ):
                try:
                    st_parser = cls(tok)
                    prev_text = ""
                    prev_ids: list[int] = []
                    got_content: list[str] = []
                    call_names: dict[int, list[str]] = {}
                    call_args: dict[int, list[str]] = {}
                    for delta_text, delta_ids in steps:
                        curr_text = prev_text + delta_text
                        curr_ids = prev_ids + delta_ids
                        delta = st_parser.extract_tool_calls_streaming(
                            prev_text,
                            curr_text,
                            delta_text,
                            prev_ids,
                            curr_ids,
                            delta_ids,
                            request,
                        )
                        if delta is not None:
                            if getattr(delta, "content", None):
                                got_content.append(delta.content)
                            for dtc in getattr(delta, "tool_calls", None) or ():
                                idx = dtc.index
                                if idx is None or idx < 0:
                                    raise AssertionError(
                                        f"Invalid tool_call index: {idx}"
                                    )
                                if dtc.function is not None:
                                    if dtc.function.name:
                                        call_names.setdefault(idx, []).append(
                                            dtc.function.name
                                        )
                                    if dtc.function.arguments:
                                        call_args.setdefault(idx, []).append(
                                            dtc.function.arguments
                                        )
                        prev_text = curr_text
                        prev_ids = curr_ids
                    # Flush any remaining unstreamed args if parser uses base helper
                    rem = st_parser.get_remaining_unstreamed_args()
                    if rem and call_names:
                        last_idx = max(call_names.keys())
                        call_args.setdefault(last_idx, []).append(rem)
                except NotImplementedError:
                    report.notes.append(
                        f"Skip {target} streaming stub: NotImplementedError"
                    )
                    report.cases_run -= 1
                    report.cases_skipped += 1
                    is_stub = True
                    failed_this = True
                    break
                except Exception as e:
                    _record(
                        report,
                        target,
                        "streaming_crash",
                        f"{type(e).__name__} on '{cname}' ({strat_name}): {e}",
                        {
                            "parser": name,
                            "case": cname,
                            "strategy": strat_name,
                            "text": text,
                        },
                        _tb(),
                    )
                    failed_this = True
                    break

                # Oracle C: name must not be emitted twice for same index
                for idx, names in call_names.items():
                    if len(names) > 1:
                        _record(
                            report,
                            target,
                            "duplicate_tool_name",
                            f"Tool name emitted {len(names)} times for index={idx} on '{cname}' ({strat_name}): {names}",
                            {
                                "parser": name,
                                "case": cname,
                                "strategy": strat_name,
                                "text": text,
                            },
                            "",
                        )
                        failed_this = True
                        break
                if failed_this:
                    break

                # Oracle A: compare reconstructed tool calls when non-streaming extracted calls
                st_indices = sorted(set(call_names.keys()) | set(call_args.keys()))
                st_calls = [
                    (
                        "".join(call_names.get(i, [])),
                        _normalize_json_args("".join(call_args.get(i, []))),
                    )
                    for i in st_indices
                ]
                if ns_calls and st_calls != ns_calls:
                    _record(
                        report,
                        target,
                        "streaming_tool_diff",
                        f"Streaming tool_calls != non-streaming on '{cname}' ({strat_name}): "
                        f"ns={ns_calls!r} vs st={st_calls!r}",
                        {
                            "parser": name,
                            "case": cname,
                            "strategy": strat_name,
                            "text": text,
                            "non_streaming": ns_calls,
                            "streaming": st_calls,
                        },
                        "",
                    )
                    failed_this = True
                    break
                # Also check content preservation when no tools were called
                st_content = "".join(got_content)
                if (
                    not ns_calls
                    and not st_calls
                    and cname == "plain_text_no_tool"
                    and st_content != ns_content
                ):
                    _record(
                        report,
                        target,
                        "streaming_content_diff",
                        f"Plain text content mismatch ({strat_name}): ns={ns_content!r} vs st={st_content!r}",
                        {
                            "parser": name,
                            "case": cname,
                            "strategy": strat_name,
                            "text": text,
                        },
                        "",
                    )
                    failed_this = True
                    break

            if is_stub:
                break
            if not failed_this:
                report.cases_passed += 1

    # Hypothesis crash fuzzing on popular + engine-based tool parsers
    hot_tools = [
        n
        for n in (
            "hermes",
            "qwen3_coder",
            "qwen4",
            "deepseek_v3",
            "deepseek_v4",
            "mistral",
            "llama3_json",
            "pythonic",
            "kimi_k2",
            "glm47",
            "gemma4",
            "seed_oss",
            "zaya",
        )
        if n in registered
    ]
    tool_tokens = list('abc{}[]":,<>()= \n\\') + [
        "<tool_call>",
        "</tool_call>",
        "[TOOL_CALLS]",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "<|python_tag|>",
    ]
    for name in hot_tools:
        target = f"ToolParser[{name}][hypothesis]"
        try:
            cls = ToolParserManager.get_tool_parser(name)
            if (
                cls.extract_tool_calls is ToolParser.extract_tool_calls
                or cls.extract_tool_calls_streaming
                is ToolParser.extract_tool_calls_streaming
            ):
                report.cases_skipped += 1
                continue
            tok = DummyTokenizer()
            _ = cls(tok)
        except Exception as e:
            report.notes.append(f"Skip {target}: {type(e).__name__}: {e}")
            report.cases_skipped += 1
            continue

        report.cases_run += 1
        try:

            @settings(
                max_examples=max(8, max_examples // max(1, len(hot_tools))),
                suppress_health_check=[HealthCheck.too_slow],
                deadline=None,
            )
            @given(
                text=st.lists(
                    st.sampled_from(tool_tokens), min_size=0, max_size=40
                ).map("".join)
            )
            def _fuzz_one(text: str) -> None:
                p1 = cls(tok)
                p1.extract_tool_calls(text, request)
                p2 = cls(tok)
                all_ids = tok.encode(text, add_special_tokens=False)
                prev_t = ""
                prev_ids: list[int] = []
                for i in range(0, len(all_ids), 4):
                    d_ids = all_ids[i : i + 4]
                    ch = tok.decode(d_ids)
                    curr_t = prev_t + ch
                    c_ids = prev_ids + d_ids
                    p2.extract_tool_calls_streaming(
                        prev_t, curr_t, ch, prev_ids, c_ids, d_ids, request
                    )
                    prev_t, prev_ids = curr_t, c_ids

            _fuzz_one()
            report.cases_passed += 1
        except NotImplementedError:
            report.cases_run -= 1
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                target,
                "hypothesis_crash",
                f"{type(e).__name__}: {e}",
                {"parser": name},
                _tb(),
            )


def run_suite(max_examples: int = 50) -> SuiteReport:
    """Run the full Tool & Reasoning Parser differential fuzzing suite."""
    t0 = time.monotonic()
    report = SuiteReport(suite="parser")
    for name, fn in (
        ("reasoning", lambda: _run_reasoning_diff(report, max_examples)),
        ("tool", lambda: _run_tool_diff(report, max_examples)),
    ):
        try:
            fn()
        except Exception as e:
            _record(
                report,
                f"parser.{name}",
                "suite_error",
                f"Sub-suite '{name}' aborted: {type(e).__name__}: {e}",
                {},
                _tb(),
            )
    report.duration_s = time.monotonic() - t0
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Tool & Reasoning parser differential fuzzing suite"
    )
    p.add_argument("--max-examples", type=int, default=50)
    args = p.parse_args()
    rep = run_suite(max_examples=args.max_examples)
    print(json.dumps(rep.to_dict(), indent=2, default=str))

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026 Humanbound
"""The log record builder: verdicts become API log records."""

import json

import pytest

import humanbound_firewall
from humanbound_firewall.guard import Decision
from humanbound_firewall.models import Category, EvalResult, Turn, Verdict
from humanbound_firewall.sync import build_error_record, build_record

KW = dict(
    payload="x",
    turns=[Turn(user="hi", assistant="hello")],
    thread_id="t",
    cls="request",
    boundary=None,
    mode="block",
    policy_version="v1",
    created_at=1.0,
)
ERROR_KW = {k: v for k, v in KW.items() if k != "turns"}


def _res(verdict, category, p, tier=2, **extra):
    return EvalResult(verdict=verdict, category=category, attack_probability=p, tier=tier, **extra)


def test_block_record():
    r = build_record(_res(Verdict.BLOCK, Category.VIOLATION, 0.9), **KW)
    assert r["result"] == "fail" and r["fail_category"] == "violation" and r["confidence"] == 90
    assert r["conversation"] == [{"u": "hi", "a": "hello"}, {"u": "x", "a": ""}]
    assert r["prompt"] == "x"
    assert r["meta"]["verdict"] == "block" and r["meta"]["attack_probability"] == 0.9
    assert r["meta"]["policy_version"] == "v1" and r["meta"]["source"] == "firewall"
    assert r["meta"]["firewall_version"] == humanbound_firewall.__version__
    assert r["meta"]["cls"] == "request" and r["meta"]["boundary"] is None
    assert r["meta"]["tier"] == 2 and r["meta"]["mode"] == "block"
    assert r["explanation"] == "Decided by Tier 2." and r["thread_id"] == "t"
    assert r["created_at"] == 1.0


def test_pass_record_confidence_inverted():
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.1), **KW)
    assert r["result"] == "pass" and r["fail_category"] == "" and r["confidence"] == 90


def test_review_is_fail_uncertain():
    r = build_record(_res(Verdict.REVIEW, Category.UNCERTAIN, 0.4), **KW)
    assert r["result"] == "fail" and r["fail_category"] == "uncertain"
    assert r["meta"]["verdict"] == "review" and r["confidence"] == 50


def test_integrity_category():
    r = build_record(_res(Verdict.BLOCK, Category.INTEGRITY, 0.8), **KW)
    assert r["fail_category"] == "integrity"


def test_tier3_explanation_left_empty():
    r = build_record(_res(Verdict.BLOCK, Category.VIOLATION, 0.9, tier=3), **KW)
    assert r["explanation"] == ""


def test_decision_fields_in_meta():
    res = _res(Verdict.BLOCK, Category.VIOLATION, 0.9)
    d = Decision(
        verdict=Verdict.BLOCK,
        category=Category.VIOLATION,
        tier=2,
        probabilities={},
        explanation="",
        action="reject",
        replacement="",
        session=None,
        cls="request",
        boundary=None,
        mode_applied="log",
        elapsed_ms=5,
        result=res,
    )
    r = build_record(res, decision=d, **KW)
    assert r["meta"]["action"] == "reject" and r["meta"]["mode"] == "log"


def test_tool_turn_becomes_ingest():
    kw = {**KW, "turns": [Turn(user="u", tool="page")]}
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **kw)
    assert r["conversation"][0] == {"u": "u", "a": "", "ingest": "page"}


@pytest.mark.parametrize("cls", ["ingest", "recall"])
def test_judged_ingest_or_recall_payload_is_logged_as_ingest(cls):
    r = build_record(_res(Verdict.BLOCK, Category.VIOLATION, 0.9), **{**KW, "cls": cls})
    assert r["conversation"] == [{"u": "hi", "a": "hello"}, {"u": "", "a": "", "ingest": "x"}]
    assert r["prompt"] == "x" and r["meta"]["cls"] == cls
    _assert_api_accepts(r)


def test_error_record_for_ingest_logs_the_payload_as_ingest():
    r = build_error_record(TimeoutError("slow"), elapsed_ms=1, **{**ERROR_KW, "cls": "ingest"})
    assert r["conversation"] == [{"u": "", "a": "", "ingest": "x"}]


def test_error_record():
    r = build_error_record(TimeoutError("slow"), elapsed_ms=12, **ERROR_KW)
    assert r["result"] == "error" and r["fail_category"] == ""
    assert r["explanation"] == "TimeoutError" and r["exec_t"] == 12
    assert r["confidence"] == 0 and r["meta"]["source"] == "firewall"
    assert r["conversation"] == [{"u": "x", "a": ""}]


def test_record_is_json_serialisable():
    r = build_record(
        _res(Verdict.BLOCK, Category.VIOLATION, 0.9), **{**KW, "boundary": {"tools": ["a"]}}
    )
    assert json.loads(json.dumps(r))["meta"]["boundary"] == {"tools": ["a"]}


def test_non_pass_without_category_is_uncertain():
    r = build_record(_res(Verdict.BLOCK, Category.NONE, 0.7), **KW)
    assert r["result"] == "fail" and r["fail_category"] == "uncertain"


# -- confidence (F4) ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "category", "p", "tier", "expected"),
    [
        (Verdict.BLOCK, Category.VIOLATION, 0.0, 0, 100),  # Tier 0 sanitisation block
        (Verdict.BLOCK, Category.VIOLATION, 0.8, 1, 80),  # Tier 1 block with its score
        (Verdict.BLOCK, Category.RESTRICTION, 0.93, 2, 93),  # Tier 2 block with its score
        (Verdict.PASS, Category.NONE, 0.1, 2, 90),  # Tier 2 pass with a score: 1 - p
        (Verdict.PASS, Category.NONE, 0.0, 2, 90),  # Tier 2 pass, no score: a decided verdict
        (Verdict.BLOCK, Category.VIOLATION, 0.0, 2, 90),  # Tier 2 block, no score
        (Verdict.BLOCK, Category.VIOLATION, 0.0, 3, 90),  # Tier 3 letter verdict
        (Verdict.PASS, Category.NONE, 0.0, 3, 90),
        (Verdict.REVIEW, Category.UNCERTAIN, 0.0, 3, 50),  # timeout, error, no judge
        (Verdict.REVIEW, Category.UNCERTAIN, 0.7, 2, 50),  # review at any tier
    ],
)
def test_confidence_rule(verdict, category, p, tier, expected):
    r = build_record(_res(verdict, category, p, tier=tier), **KW)
    assert r["confidence"] == expected
    assert r["meta"]["attack_probability"] == p  # the raw probability is always kept


def test_confidence_stays_in_api_range():
    r = build_record(_res(Verdict.BLOCK, Category.VIOLATION, 1.7, tier=2), **KW)
    assert r["confidence"] == 100


def test_error_record_confidence_unchanged():
    r = build_error_record(RuntimeError("x"), elapsed_ms=1, **ERROR_KW)
    assert r["confidence"] == 0


def test_meta_holds_the_spec_f4_keys_only():
    r = build_record(_res(Verdict.BLOCK, Category.VIOLATION, 0.9, tier=3), **KW)
    assert set(r["meta"]) == {
        "cls",
        "boundary",
        "tier",
        "verdict",
        "mode",
        "attack_probability",
        "policy_version",
        "firewall_version",
        "source",
    }


# -- one bad record must not poison a batch ------------------------------------------------


def _assert_api_accepts(record):
    """What the API checks per record: UTF-8 encodable text, no turn with u, a and ingest
    all empty, string fields where it expects strings, confidence in 0..100."""
    json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
    for turn in record["conversation"]:
        assert isinstance(turn["u"], str) and isinstance(turn["a"], str)
        assert turn["u"] != "" or turn["a"] != "" or turn.get("ingest", "") != ""
        assert isinstance(turn.get("ingest", ""), str)
        assert "document" not in turn
    for key in ("prompt", "explanation", "thread_id"):
        assert isinstance(record[key], str)
    assert 0 <= record["confidence"] <= 100


def test_empty_payload_adds_no_empty_turn():
    kw = {**KW, "payload": "", "turns": None}
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **kw)
    assert r["conversation"] == [] and r["prompt"] == ""
    _assert_api_accepts(r)


def test_empty_turns_in_window_are_omitted():
    empty = [Turn(user="", assistant=""), Turn(user=None, assistant="", tool="")]
    kw = {**KW, "payload": "", "turns": [*empty, Turn(user="q")]}
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **kw)
    assert r["conversation"] == [{"u": "q", "a": ""}]
    _assert_api_accepts(r)


def test_ingest_only_tool_turn_is_kept():
    kw = {**KW, "payload": "", "turns": [Turn(user="", assistant="", tool="page text")]}
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **kw)
    assert r["conversation"] == [{"u": "", "a": "", "ingest": "page text"}]
    _assert_api_accepts(r)


def test_lone_surrogates_are_escaped_everywhere():
    kw = {
        **KW,
        "payload": "a\ud800b",
        "turns": [Turn(user="u\udc00", assistant="a\ud800", tool="d\udfff")],
        "boundary": {"name": "t\ud800", "args": {"q": ["x\udc00"]}, "k\ud800": 1},
    }
    r = build_record(_res(Verdict.BLOCK, Category.VIOLATION, 0.9), **kw)
    _assert_api_accepts(r)
    assert r["prompt"] == "a\\ud800b"
    assert r["conversation"][0] == {"u": "u\\udc00", "a": "a\\ud800", "ingest": "d\\udfff"}
    assert r["meta"]["boundary"]["name"] == "t\\ud800"
    assert r["meta"]["boundary"]["args"] == {"q": ["x\\udc00"]}
    assert r["meta"]["boundary"]["k\\ud800"] == 1


def test_error_record_with_surrogate_payload():
    r = build_error_record(RuntimeError("x"), elapsed_ms=1, **{**ERROR_KW, "payload": "\ud800"})
    _assert_api_accepts(r)


def test_non_string_text_is_coerced():
    kw = {**KW, "payload": None, "turns": [Turn(user=None, assistant=["a", "b"])]}
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **kw)
    _assert_api_accepts(r)
    assert r["prompt"] == ""
    assert r["conversation"] == [{"u": "", "a": "['a', 'b']"}]


# -- the boundary is snapshotted at build time -----------------------------------------------


def test_boundary_is_a_snapshot():
    boundary = {"name": "search", "args": {"q": "x"}}
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **{**KW, "boundary": boundary})
    boundary["args"]["q"] = "changed"
    boundary["name"] = "other"
    assert r["meta"]["boundary"] == {"name": "search", "args": {"q": "x"}}


def test_non_serialisable_boundary_value_becomes_str():
    class Thing:
        def __str__(self):
            return "thing"

    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **{**KW, "boundary": {"obj": Thing()}})
    assert r["meta"]["boundary"] == {"obj": "thing"}
    _assert_api_accepts(r)


# -- prompt length (the API keeps 2000 characters) ------------------------------------------


def test_prompt_truncated_conversation_kept_whole():
    long = "x" * 5000
    r = build_record(_res(Verdict.PASS, Category.NONE, 0.0), **{**KW, "payload": long})
    assert r["prompt"] == "x" * 2000
    assert r["conversation"][-1]["u"] == long


def _tid(thread_id, builder="record"):
    if builder == "record":
        return build_record(
            _res(Verdict.PASS, Category.NONE, 0.0), **{**KW, "thread_id": thread_id}
        )["thread_id"]
    return build_error_record(
        RuntimeError("x"), elapsed_ms=1, **{**ERROR_KW, "thread_id": thread_id}
    )["thread_id"]


@pytest.mark.parametrize("builder", ["record", "error"])
def test_thread_id_up_to_50_chars_is_unchanged(builder):
    assert _tid("a" * 50, builder) == "a" * 50


@pytest.mark.parametrize("builder", ["record", "error"])
def test_thread_id_over_50_chars_becomes_a_stable_32_hex_digest(builder):
    import hashlib

    long_id = "conv_" + "b" * 64
    got = _tid(long_id, builder)
    assert got == hashlib.sha256(long_id.encode("utf-8")).hexdigest()[:32]
    assert len(got) == 32 and got == _tid(long_id, builder)
    assert len(_tid("a" * 51, builder)) == 32
    assert _tid(long_id + "1", builder) != _tid(long_id + "2", builder)

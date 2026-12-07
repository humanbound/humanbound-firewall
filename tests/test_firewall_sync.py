# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026 Humanbound
"""Firewall + log sync: one record per judged payload, never raised into the caller."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from humanbound_firewall.firewall import Firewall
from humanbound_firewall.models import AgentConfig
from humanbound_firewall.session import Session

FIXTURES = Path(__file__).parent / "fixtures"


def _firewall(sender=None, **options):
    # No streamer, no classifier: every payload resolves at Tier 3 as "review" without a model.
    return Firewall(AgentConfig(business_scope="x"), log_sender=sender, **options)


def _records(sender):
    return [c.args[0] for c in sender.enqueue.call_args_list]


def test_evaluate_enqueues_one_record():
    sender = MagicMock()
    fw = _firewall(sender)
    result = fw.evaluate("hi")
    assert sender.enqueue.call_count == 1
    (record,) = _records(sender)
    assert record["prompt"] == "hi"
    assert record["meta"]["policy_version"] == fw.policy_version
    assert record["meta"]["cls"] == "request"
    assert "action" not in record["meta"]
    assert sender.enqueue.call_args.args[1] is result


def test_inspect_logs_once():
    sender = MagicMock()
    d = _firewall(sender).inspect("hi")
    assert sender.enqueue.call_count == 1
    (record,) = _records(sender)
    assert record["meta"]["action"] == d.action
    assert record["meta"]["mode"] == d.mode_applied


def test_session_id_wins_over_session_thread():
    sender = MagicMock()
    _firewall(sender).evaluate("hi", session_id="abc", session=Session.new())
    assert _records(sender)[0]["thread_id"] == "abc"


def test_session_thread_id_used():
    sender = MagicMock()
    session = Session.new()
    _firewall(sender).inspect("hi", session=session)
    assert _records(sender)[0]["thread_id"] == session.thread_id


def test_passthrough_not_logged():
    sender = MagicMock()
    _firewall(sender, mode_by_class={"request": "passthrough"}).inspect("hi")
    sender.enqueue.assert_not_called()


def test_disabled_class_not_logged():
    sender = MagicMock()
    _firewall(sender, classes=("request",)).inspect("page", cls="ingest")
    sender.enqueue.assert_not_called()


def test_engine_failure_logged_as_error():
    sender = MagicMock()
    fw = _firewall(sender)
    session = Session.new()
    with patch.object(fw, "_run_tiers", side_effect=RuntimeError("down")):
        fw.inspect([{"role": "user", "content": "the payload"}], session=session)
    (record,) = _records(sender)
    assert record["result"] == "error"
    assert record["explanation"] == "RuntimeError"
    assert record["prompt"] == "the payload"
    assert record["thread_id"] == session.thread_id


def test_tool_payload_logged_as_ingest():
    sender = MagicMock()
    _firewall(sender).evaluate(
        [
            {"role": "user", "content": "read the page"},
            {"role": "tool", "content": "<page text>"},
        ]
    )
    (record,) = _records(sender)
    assert record["meta"]["cls"] == "ingest"
    assert record["prompt"] == "<page text>"
    assert record["conversation"][0]["u"] == "read the page"


def test_window_turns_in_conversation():
    sender = MagicMock()
    _firewall(sender).evaluate(
        "second",
        window=[{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}],
    )
    (record,) = _records(sender)
    assert record["conversation"] == [{"u": "first", "a": "ok"}, {"u": "second", "a": ""}]


def test_no_sender_no_logging():
    with patch("humanbound_firewall.firewall.build_record") as build:
        result = _firewall().evaluate("hi")
    assert result.verdict is not None
    build.assert_not_called()


def test_logging_never_raises():
    sender = MagicMock()
    sender.enqueue.side_effect = RuntimeError("boom")
    fw = _firewall(sender)
    fw.evaluate("hi")
    fw.inspect("hi")
    with patch.object(fw, "_run_tiers", side_effect=ValueError("down")):
        fw.inspect("hi")


def test_from_config_project_id_requires_key(tmp_path):
    with pytest.raises(ValueError):
        Firewall.from_config(FIXTURES / "agent.yaml", project_id="p")
    with pytest.raises(ValueError):
        Firewall.from_config(FIXTURES / "agent.yaml", api_key="k")


def test_from_config_builds_sender_with_firewall_metrics(monkeypatch):
    monkeypatch.delenv("HUMANBOUND_API_URL", raising=False)
    with patch("humanbound_firewall.firewall.LogSender") as sender_cls:
        fw = Firewall.from_config(FIXTURES / "agent.yaml", project_id="p", api_key="k")
    sender_cls.assert_called_once_with(
        "p", "k", "https://api.humanbound.ai/api", metrics=fw.metrics
    )
    assert fw._log_sender is sender_cls.return_value


def test_from_config_without_project_has_no_sender():
    with patch("humanbound_firewall.firewall.LogSender") as sender_cls:
        fw = Firewall.from_config(FIXTURES / "agent.yaml")
    sender_cls.assert_not_called()
    assert fw._log_sender is None


def test_resolve_base_url_precedence(monkeypatch):
    monkeypatch.delenv("HUMANBOUND_API_URL", raising=False)
    assert Firewall._resolve_base_url(None) == "https://api.humanbound.ai/api"
    monkeypatch.setenv("HUMANBOUND_API_URL", "https://env.example/api")
    assert Firewall._resolve_base_url(None) == "https://env.example/api"
    assert Firewall._resolve_base_url("https://arg.example/api") == "https://arg.example/api"


def test_close_and_context_manager():
    sender = MagicMock()
    with _firewall(sender) as fw:
        fw.evaluate("hi")
    sender.close.assert_called_once()


def test_close_without_sender_is_a_no_op():
    _firewall().close()


# -- records the API accepts, whatever the caller passed ---------------------------------


def test_empty_tool_output_adds_no_empty_turn():
    sender = MagicMock()
    _firewall(sender).evaluate(
        [{"role": "user", "content": "read the page"}, {"role": "tool", "content": ""}]
    )
    (record,) = _records(sender)
    assert record["conversation"] == [{"u": "read the page", "a": ""}]


def test_empty_evaluate_has_empty_conversation():
    sender = MagicMock()
    _firewall(sender).evaluate("")
    (record,) = _records(sender)
    assert record["conversation"] == [] and record["prompt"] == ""


def test_surrogate_payload_and_boundary_are_escaped():
    sender = MagicMock()
    _firewall(sender).inspect("hi\ud800", cls="ingest", boundary={"name": "t\udc00"})
    (record,) = _records(sender)
    assert record["prompt"] == "hi\\ud800"
    assert record["meta"]["boundary"] == {"name": "t\\udc00"}


@pytest.mark.parametrize(
    ("content", "prompt"),
    [(None, ""), ([{"type": "text", "text": "hi"}], "[{'type': 'text', 'text': 'hi'}]")],
)
def test_engine_failure_with_odd_content(content, prompt):
    sender = MagicMock()
    fw = _firewall(sender)
    with patch.object(fw, "_run_tiers", side_effect=RuntimeError("down")):
        fw.inspect([{"role": "user", "content": content}])
    (record,) = _records(sender)
    assert record["result"] == "error" and record["prompt"] == prompt


def test_boundary_mutated_after_evaluate_does_not_change_the_record():
    sender = MagicMock()
    boundary = {"name": "search", "args": {"q": "x"}}
    _firewall(sender).evaluate("page", cls="ingest", boundary=boundary)
    boundary["args"]["q"] = "changed"
    (record,) = _records(sender)
    assert record["meta"]["boundary"] == {"name": "search", "args": {"q": "x"}}


# -- minors ----------------------------------------------------------------------------------


def test_project_sync_repr_hides_the_api_key():
    from humanbound_firewall.firewall import _ProjectSync

    state = _ProjectSync("p", "secret-key", "https://x", None, "raise")
    assert "secret-key" not in repr(state)


def test_passthrough_config_mode_not_logged_by_evaluate():
    sender = MagicMock()
    fw = Firewall(AgentConfig(business_scope="x", mode="passthrough"), log_sender=sender)
    fw.evaluate("hi")
    sender.enqueue.assert_not_called()


def test_passthrough_config_mode_not_logged_by_inspect_with_guard_override():
    sender = MagicMock()
    fw = Firewall(
        AgentConfig(business_scope="x", mode="passthrough"), log_sender=sender, mode="block"
    )
    fw.inspect("hi")
    sender.enqueue.assert_not_called()


def test_policy_swapped_mid_evaluation_does_not_mix_policies():
    from humanbound_firewall.models import EvalResult, Verdict

    old = AgentConfig(business_scope="old scope", policy_version="v1", tier2_min_turns=0)
    new = AgentConfig(business_scope="new scope", policy_version="v2", tier2_min_turns=0)
    sender = MagicMock()
    seen = {}

    class Swapping:
        def classify(self, conversation):
            fw._config = new  # a sync() lands while this evaluation is in Tier 2
            return {"decision": "ESCALATE"}

    def judge(system_prompt, user_prompt, timeout, session_id):
        seen["system_prompt"] = system_prompt
        return EvalResult(verdict=Verdict.PASS)

    fw = Firewall(old, streamer=object(), scope_classifier=Swapping(), log_sender=sender)
    with patch.object(fw, "_stream_judge", side_effect=judge):
        fw.evaluate("hi")
    assert "old scope" in seen["system_prompt"] and "new scope" not in seen["system_prompt"]
    (record,) = _records(sender)
    assert record["meta"]["policy_version"] == "v1"
    assert fw.policy_version == "v2"


def test_prompt_cache_key_includes_policy_version():
    from humanbound_firewall.cache import PromptCache

    a = AgentConfig(business_scope="x", policy_version="v1")
    b = AgentConfig(business_scope="x", policy_version="v2")
    assert PromptCache._hash_config(a) != PromptCache._hash_config(b)


def test_injected_sender_counts_on_firewall_metrics():
    from humanbound_firewall.sync import LogSender

    post = MagicMock(return_value=MagicMock(status_code=202))
    sender = LogSender("p", "k", "https://x", post=post, register_atexit=False)
    fw = _firewall(sender)
    assert sender.metrics is fw.metrics
    fw.evaluate("hi")
    fw.close()
    assert fw.metrics.logs_sent == 1


def test_engine_failure_logs_the_policy_it_was_judged_under():
    old = AgentConfig(business_scope="old", policy_version="v1")
    new = AgentConfig(business_scope="new", policy_version="v2")
    sender = MagicMock()
    fw = Firewall(old, log_sender=sender)

    def swap_then_fail(*args, **kwargs):
        fw._config = new  # a sync() lands, then this evaluation fails
        raise RuntimeError("down")

    with patch.object(fw, "_run_tiers", side_effect=swap_then_fail):
        fw.inspect("hi")
    (record,) = _records(sender)
    assert record["result"] == "error" and record["meta"]["policy_version"] == "v1"


def test_prompt_cache_never_stores_an_old_policy_prompt_under_a_new_hash():
    """Thread A builds the old policy's prompt; thread B (new policy) runs meanwhile. A must not
    leave its old prompt cached under B's hash. No sleeps decide the outcome: A is released only
    once B has either finished (an unlocked cache) or is waiting on the cache's lock."""
    import threading

    from humanbound_firewall import cache as cache_mod

    a_building, release_a = threading.Event(), threading.Event()
    b_done, b_at_lock = threading.Event(), threading.Event()
    b_thread: list[threading.Thread] = []

    def build(config, session_turns=None, cls="request"):
        if config.business_scope == "old":
            a_building.set()
            release_a.wait(5)
        return f"prompt for {config.business_scope}"

    class SignallingLock:
        """The cache's lock, telling the test when thread B reaches it."""

        def __init__(self, lock):
            self._lock = lock

        def __enter__(self):
            if b_thread and threading.current_thread() is b_thread[0]:
                b_at_lock.set()
            return self._lock.__enter__()

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    old = AgentConfig(business_scope="old", policy_version="v1")
    new = AgentConfig(business_scope="new", policy_version="v2")
    cache = cache_mod.PromptCache()
    if hasattr(cache, "_lock"):
        cache._lock = SignallingLock(cache._lock)
    with patch.object(cache_mod, "build_system_prompt", side_effect=build):
        a = threading.Thread(target=cache.get_or_build, args=(old,))
        a.start()
        assert a_building.wait(5)
        b = threading.Thread(target=lambda: (cache.get_or_build(new), b_done.set()))
        b_thread.append(b)
        b.start()
        for _ in range(500):  # until B finished or is blocked on the lock
            if b_done.is_set() or b_at_lock.is_set():
                break
            b_done.wait(0.01)
        release_a.set()
        a.join(5)
        b.join(5)
        # Whatever policy the cache now holds, its stored prompt is that policy's prompt.
        stored = {cache_mod.PromptCache._hash_config(c): c for c in (old, new)}[cache._config_hash]
        assert cache._base_prompts["request"] == f"prompt for {stored.business_scope}"
        assert cache.get_or_build(new) == "prompt for new"

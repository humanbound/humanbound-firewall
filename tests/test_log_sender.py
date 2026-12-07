# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026 Humanbound
"""The background LogSender: batching, retry, drop and bounded flush."""

import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from humanbound_firewall.metrics import Metrics
from humanbound_firewall.sync import LogSender

BASE = "https://api.example.test/api"


class FakePost:
    """Records calls; answers with the given status codes (last one repeats)."""

    def __init__(self, *statuses, gate=None):
        self.statuses = list(statuses) or [202]
        self.calls = []
        self.gate = gate
        self.called = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, url, json=None, headers=None, timeout=None):
        with self._lock:
            self.calls.append(SimpleNamespace(url=url, json=json, headers=headers, timeout=timeout))
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        self.called.set()
        if self.gate is not None:
            self.gate.wait()
        if isinstance(status, BaseException):
            raise status
        return MagicMock(status_code=status, text=f"status {status}")


@pytest.fixture
def make_sender():
    senders = []
    gates = []

    def _make(post, *, gate=None, **kw):
        delays = []
        kw.setdefault("metrics", Metrics())
        s = LogSender("p1", "k1", BASE, post=post, sleep=delays.append, register_atexit=False, **kw)
        s.delays = delays
        senders.append(s)
        if gate is not None:
            gates.append(gate)
        return s

    yield _make
    for g in gates:
        g.set()
    for s in senders:
        s.close(timeout=2.0)
        assert not s._thread.is_alive()


def test_batches_up_to_100(make_sender):
    post = FakePost(202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    for i in range(250):
        s.enqueue({"i": i})
    s.flush()
    assert [len(c.json["logs"]) for c in post.calls] == [100, 100, 50]
    assert [r["i"] for c in post.calls for r in c.json["logs"]] == list(range(250))
    assert all(c.url == f"{BASE}/firewall/p1" for c in post.calls)
    assert all(c.headers == {"x-api-key": "k1"} for c in post.calls)
    assert all(c.timeout == 10 for c in post.calls)
    assert m.logs_sent == 250


def test_tier3_explanation_filled(make_sender):
    post = FakePost(202)
    seen = []

    def wait_explanation(timeout=None):
        seen.append(timeout)
        return "because"

    s = make_sender(post)
    s.enqueue({"explanation": ""}, SimpleNamespace(tier=3, wait_explanation=wait_explanation))
    s.enqueue({"explanation": "Decided by Tier 2."}, SimpleNamespace(tier=2))
    s.flush()
    logs = post.calls[0].json["logs"]
    assert logs[0]["explanation"] == "because"
    assert logs[1]["explanation"] == "Decided by Tier 2."
    assert seen == [30]


def test_retry_then_success(make_sender):
    post = FakePost(500, 429, 202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"i": 0})
    s.flush()
    assert len(post.calls) == 3
    assert s.delays == [1, 2]
    assert m.logs_sent == 1 and m.logs_failed_batches == 0


def test_drop_after_backoff_exhausted(make_sender):
    post = FakePost(503)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"i": 0})
    s.flush()
    assert s.delays == [1, 2, 4, 8, 16]
    assert len(post.calls) == 6
    assert m.logs_failed_batches == 1 and m.logs_sent == 0


def test_402_drops_and_warns_once(make_sender, caplog):
    post = FakePost(402)
    m = Metrics()
    s = make_sender(post, metrics=m)
    with caplog.at_level(logging.WARNING, logger="humanbound_firewall.sync"):
        s.enqueue({"i": 0})
        s.flush()
        s.enqueue({"i": 1})
        s.flush()
    assert len(post.calls) == 2
    assert m.logs_failed_batches == 2
    assert len([r for r in caplog.records if r.name == "humanbound_firewall.sync"]) == 1


def test_401_stops_sender(make_sender):
    post = FakePost(401)
    s = make_sender(post)
    s.enqueue({"i": 0})
    s.flush()
    assert s.stopped is True
    s.enqueue({"i": 1})
    s.flush()
    assert len(post.calls) == 1


def test_full_queue_drops_and_counts(make_sender):
    gate = threading.Event()
    post = FakePost(202, gate=gate)
    m = Metrics()
    s = make_sender(post, gate=gate, metrics=m, maxsize=2, batch_size=1)
    s.enqueue({"i": 0})
    assert post.called.wait(2.0)  # the first record is now in flight, queue empty
    s.enqueue({"i": 1})
    s.enqueue({"i": 2})
    s.enqueue({"i": 3})  # queue holds 2 → dropped
    assert m.logs_dropped == 1


def test_enqueue_never_blocks(make_sender):
    gate = threading.Event()
    post = FakePost(202, gate=gate)
    s = make_sender(post, gate=gate, batch_size=1)
    s.enqueue({"i": -1})
    assert post.called.wait(2.0)
    t0 = time.perf_counter()
    for i in range(1000):
        s.enqueue({"i": i})
    assert time.perf_counter() - t0 < 0.5


def test_flush_is_bounded(make_sender):
    gate = threading.Event()
    post = FakePost(202, gate=gate)
    s = make_sender(post, gate=gate, batch_size=1)
    s.enqueue({"i": 0})
    assert post.called.wait(2.0)
    t0 = time.perf_counter()
    s.flush(timeout=0.2)
    assert time.perf_counter() - t0 < 1.0


def test_network_error_is_retried(make_sender):
    post = FakePost(requests.ConnectionError("down"), 202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"i": 0})
    s.flush()
    assert len(post.calls) == 2
    assert s.delays == [1]
    assert m.logs_sent == 1


def test_non_network_error_is_not_retried(make_sender):
    post = FakePost(TypeError("not serialisable"), 202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"i": 0})
    s.flush()
    assert len(post.calls) == 1
    assert s.delays == []
    assert m.logs_failed_batches == 1 and m.logs_sent == 0


def test_os_error_is_retried(make_sender):
    post = FakePost(OSError("reset"), 202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"i": 0})
    s.flush()
    assert len(post.calls) == 2 and s.delays == [1]
    assert m.logs_sent == 1


def test_unsendable_record_is_dropped_alone(make_sender):
    post = FakePost(202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"i": 0})
    s.enqueue({"i": 1, "prompt": "\ud800"})  # not UTF-8 encodable
    s.enqueue({"i": 2, "x": float("nan")})  # requests refuses NaN
    s.enqueue({"i": 3})
    s.flush()
    assert [r["i"] for c in post.calls for r in c.json["logs"]] == [0, 3]
    assert m.logs_sent == 2 and m.logs_dropped == 2 and m.logs_failed_batches == 0


def test_batch_of_only_unsendable_records_posts_nothing(make_sender):
    post = FakePost(202)
    m = Metrics()
    s = make_sender(post, metrics=m)
    s.enqueue({"prompt": "\ud800"})
    s.flush()
    assert post.calls == []
    assert m.logs_dropped == 1


def test_tier3_explanation_is_made_encodable(make_sender):
    post = FakePost(202)
    s = make_sender(post)
    s.enqueue(
        {"explanation": ""}, SimpleNamespace(tier=3, wait_explanation=lambda timeout: "\ud800")
    )
    s.flush()
    assert post.calls[0].json["logs"][0]["explanation"] == "\\ud800"

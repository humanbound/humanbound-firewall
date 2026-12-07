# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026 Humanbound
"""Log sync: turn firewall verdicts into Humanbound API log records and ship them."""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from .guard import Decision
from .metrics import Metrics
from .models import EvalResult, Turn, Verdict

logger = logging.getLogger(__name__)

_TIER3 = 3
_POST_TIMEOUT = 10
_BACKOFF = (1, 2, 4, 8, 16)
_EXPLANATION_WAIT = 30
_MAX_PROMPT = 2000  # the API keeps this much of `prompt`
_UNKNOWN_CONFIDENCE = 50  # review / uncertain: no verdict to be confident in
_DECIDED_CONFIDENCE = 90  # a verdict reached without a score (judge letter, unscored classifier)
_TIER0_CONFIDENCE = 100  # sanitisation: the payload holds characters that are never legitimate

# The API rejects a whole batch for one bad record, so every text field a record carries is
# made a string the API can store: None is "", anything else is str(), and a lone surrogate
# (which PostgreSQL refuses) is written as its backslash escape.


def _text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    return value


_MAX_THREAD_ID = 50  # the API's limit on a log's thread_id


def _thread_id(value: Any) -> str:
    """The session id as a thread id. One over the API's limit would fail its whole batch, so
    it becomes a stable digest: the session's turns still group together."""
    text = _text(value)
    if len(text) <= _MAX_THREAD_ID:
        return text
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _clean(value: Any) -> Any:
    """`value` (parsed JSON) with every string in it, keys included, passed through _text."""
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, dict):
        return {_text(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _snapshot(boundary: dict | None) -> Any:
    """A JSON copy of the caller's boundary, taken now: the record is serialised later on the
    sender thread, and the caller may change its dict in the meantime. A value JSON cannot hold
    becomes its str(); a boundary that still cannot be copied fails this one record."""
    if boundary is None:
        return None
    return _clean(json.loads(json.dumps(boundary, default=str, allow_nan=False)))


def _conversation(turns: list[Turn] | None, payload: Any, cls: str) -> list[dict[str, str]]:
    """The window turns and the judged turn, as API turns. Content that did not come from the
    user (a tool's output, a page: anything judged as ingest or recall) goes in the turn's
    `ingest`, whatever its channel; the user's own words go in `u`. A turn with no user text, no
    assistant text and nothing ingested is left out: the API rejects it (and the batch with it).
    A tool turn that carries only what it ingested is kept."""
    out: list[dict[str, str]] = []
    for t in turns or []:
        item = {"u": _text(t.user), "a": _text(t.assistant)}
        ingest = _text(t.tool)
        if ingest:
            item["ingest"] = ingest
        if item["u"] or item["a"] or ingest:
            out.append(item)
    text = _text(payload)
    if text:
        out.append({"u": text, "a": ""} if cls == "request" else {"u": "", "a": "", "ingest": text})
    return out


def _prompt(payload: Any) -> str:
    return _text(payload)[:_MAX_PROMPT]


def _confidence(result: EvalResult, verdict: Verdict) -> int:
    """0-100 confidence in the verdict.

    review → 50. A Tier 0 block → 100. Tier 1 or 2 with an attack probability `p` (any value
    above 0; the default 0.0 means no tier supplied one) → round(100 * p) on block,
    round(100 * (1 - p)) on pass. Anything else is a verdict reached without a score (a Tier 3
    letter, an unscored Tier 2 classifier) → 90.
    """
    p = result.attack_probability or 0.0
    if verdict == Verdict.REVIEW:
        return _UNKNOWN_CONFIDENCE
    if result.tier == 0 and verdict == Verdict.BLOCK:
        return _TIER0_CONFIDENCE
    if result.tier in (1, 2) and p > 0:
        score = round(100 * (1 - p)) if verdict == Verdict.PASS else round(100 * p)
        return min(100, max(0, score))
    return _DECIDED_CONFIDENCE


def _base_meta(*, cls: str, boundary: dict | None, policy_version: str) -> dict[str, Any]:
    from . import __version__

    return {
        "cls": cls,
        "boundary": _snapshot(boundary),
        "policy_version": policy_version,
        "firewall_version": __version__,
        "source": "firewall",
    }


def build_record(
    result: EvalResult,
    *,
    payload: str,
    turns: list[Turn] | None,
    thread_id: str,
    cls: str,
    boundary: dict | None,
    mode: str,
    policy_version: str,
    decision: Decision | None = None,
    created_at: float | None = None,
) -> dict[str, Any]:
    """One API log record (a dict) for a judged payload. Pure: no network."""
    p = result.attack_probability
    verdict = Verdict(result.verdict)
    passed = verdict == Verdict.PASS
    meta = _base_meta(cls=cls, boundary=boundary, policy_version=policy_version)
    meta.update(
        tier=result.tier,
        verdict=verdict.value,
        mode=mode,
        attack_probability=p,
    )
    if decision is not None:
        meta["action"] = decision.action
        meta["mode"] = decision.mode_applied
    return {
        "thread_id": _thread_id(thread_id),
        "conversation": _conversation(turns, payload, cls),
        "prompt": _prompt(payload),
        "result": "pass" if passed else "fail",
        # The API rejects a fail with an empty category (for the whole batch).
        "fail_category": "" if passed else (result.category.value or "uncertain"),
        "explanation": "" if result.tier == _TIER3 else f"Decided by Tier {result.tier}.",
        "confidence": _confidence(result, verdict),
        "exec_t": int(result.latency_ms),
        "meta": meta,
        "created_at": time.time() if created_at is None else created_at,
    }


def build_error_record(
    error: BaseException,
    *,
    payload: str,
    thread_id: str,
    cls: str,
    boundary: dict | None,
    mode: str,
    policy_version: str,
    elapsed_ms: int,
    created_at: float | None = None,
) -> dict[str, Any]:
    """A record for an engine failure: result "error", the error class as explanation. The
    engine failed before it had a window, so the conversation is the payload alone."""
    meta = _base_meta(cls=cls, boundary=boundary, policy_version=policy_version)
    meta["mode"] = mode
    return {
        "thread_id": _thread_id(thread_id),
        "conversation": _conversation(None, payload, cls),
        "prompt": _prompt(payload),
        "result": "error",
        "fail_category": "",
        "explanation": type(error).__name__,
        "confidence": 0,
        "exec_t": int(elapsed_ms),
        "meta": meta,
        "created_at": time.time() if created_at is None else created_at,
    }


def _requests_post(*args: Any, **kwargs: Any) -> Any:
    import requests  # lazy: keeps `import humanbound_firewall` light

    return requests.post(*args, **kwargs)


def _requests_get(*args: Any, **kwargs: Any) -> Any:
    import requests  # lazy: keeps `import humanbound_firewall` light

    return requests.get(*args, **kwargs)


_FETCH_TIMEOUT = 10


class PolicySyncError(RuntimeError):
    """The project policy could not be fetched. `status` is the HTTP status, if there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def fetch_policy(
    project_id: str,
    api_key: str,
    base_url: str,
    *,
    etag: str | None = None,
    get: Callable[..., Any] | None = None,
) -> dict | None:
    """Fetch the project's firewall policy document.

    Returns the document, or None when the server answers 304 (the `etag` version is
    current). Raises PolicySyncError on network errors, non-2xx responses and bodies
    that are not a JSON object.
    """
    url = f"{base_url.rstrip('/')}/projects/{project_id}/guardrails/export/humanbound"
    headers = {"x-api-key": api_key}
    if etag:
        headers["If-None-Match"] = etag if etag.startswith('"') else f'"{etag}"'
    try:
        resp = (get or _requests_get)(url, headers=headers, timeout=_FETCH_TIMEOUT)
        status = int(resp.status_code)
    except Exception as e:  # noqa: BLE001 - any transport failure is a sync failure
        raise PolicySyncError(f"policy fetch failed: {type(e).__name__}: {e}") from e
    if status == 304:
        return None
    if not 200 <= status < 300:
        raise PolicySyncError(f"policy fetch failed: HTTP {status}", status=status)
    try:
        doc = resp.json()
    except Exception as e:  # noqa: BLE001 - requests raises its own JSONDecodeError
        raise PolicySyncError("policy fetch failed: body is not JSON", status=status) from e
    if not isinstance(doc, dict):
        raise PolicySyncError("policy fetch failed: body is not a JSON object", status=status)
    return doc


class LogSender:
    """Ships log records to `POST {base_url}/firewall/{project_id}` from one daemon thread.

    `enqueue` never blocks and never raises: a full buffer drops the record and counts
    it. The thread sends a batch once it holds `batch_size` records, or `interval`
    seconds after the first record of the batch arrived, or at once when a flush or
    close asks for it. `429`, `5xx` and network errors are retried with backoff
    (1, 2, 4, 8, 16 s) and then dropped; `400`/`402` drop the batch; `401`/`403` drop
    it and stop the sender. Warnings go to the module logger, once per distinct cause.
    """

    def __init__(
        self,
        project_id: str,
        api_key: str,
        base_url: str,
        *,
        metrics: Metrics | None = None,
        post: Callable[..., Any] | None = None,
        sleep: Callable[[float], Any] = time.sleep,
        batch_size: int = 100,
        interval: float = 2.0,
        maxsize: int = 10_000,
        register_atexit: bool = True,
    ):
        self._url = f"{base_url.rstrip('/')}/firewall/{project_id}"
        self._headers = {"x-api-key": api_key}
        self.metrics = metrics if metrics is not None else Metrics()
        self._post = post
        self._sleep = sleep
        self._batch_size = max(1, batch_size)
        self._interval = interval
        self._maxsize = maxsize

        self._cond = threading.Condition()
        self._buf: deque[tuple[dict, Any]] = deque()  # guarded by _cond
        self._in_flight = 0
        self._flushers = 0
        self._closing = False
        self._stopped = False
        self._warned: set[str] = set()
        self._warn_lock = threading.Lock()

        self._thread = threading.Thread(target=self._run, name="humanbound-log-sender", daemon=True)
        self._thread.start()
        self._atexit = register_atexit
        if register_atexit:
            atexit.register(self.close)

    @property
    def stopped(self) -> bool:
        return self._stopped

    # -- caller side ------------------------------------------------------------------

    def enqueue(self, record: dict, result: EvalResult | None = None) -> None:
        """Queue one record. Never blocks on the network, never raises."""
        try:
            with self._cond:
                if self._stopped or self._closing:
                    return
                if len(self._buf) >= self._maxsize:
                    full = True
                else:
                    full = False
                    self._buf.append((record, result))
                    n = len(self._buf)
                    if n == 1 or n >= self._batch_size:
                        self._cond.notify_all()
            if full:
                self.metrics.add_logs_dropped()
                self._warn_once("full", "log queue full; dropping log records")
        except Exception:  # noqa: BLE001 - never raise into the request path
            pass

    def flush(self, timeout: float = 5.0) -> None:
        """Send what is queued; return when done or after `timeout` seconds."""
        deadline = time.monotonic() + timeout
        with self._cond:
            self._flushers += 1
            self._cond.notify_all()
            try:
                while (self._buf or self._in_flight) and self._thread.is_alive():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)
            finally:
                self._flushers -= 1

    def close(self, timeout: float = 5.0) -> None:
        """Flush (bounded by `timeout` in total), then stop the thread."""
        deadline = time.monotonic() + timeout
        try:
            self.flush(timeout)
            with self._cond:
                self._closing = True
                self._cond.notify_all()
            self._thread.join(max(0.0, deadline - time.monotonic()))
        finally:
            if self._atexit:
                self._atexit = False
                atexit.unregister(self.close)

    # -- worker side ------------------------------------------------------------------

    def _run(self) -> None:
        while True:
            with self._cond:
                batch = self._take_batch()
                if batch is None:
                    self._cond.notify_all()
                    return
                self._in_flight = len(batch)
            try:
                self._send(batch)
            except Exception as e:  # noqa: BLE001 - the thread must survive anything
                self.metrics.add_logs_failed_batch()
                self._warn_once(f"error:{type(e).__name__}", f"log sender error: {e!r}")
            finally:
                with self._cond:
                    self._in_flight = 0
                    self._cond.notify_all()

    def _take_batch(self) -> list[tuple[dict, Any]] | None:
        """Wait (holding _cond) for a batch to be due. None means: exit the thread."""
        deadline: float | None = None
        while True:
            if self._stopped:
                return None
            n = len(self._buf)
            if n >= self._batch_size or (n and (self._flushers or self._closing)):
                break
            if not n:
                if self._closing:
                    return None
                self._cond.wait()
                continue
            if deadline is None:
                deadline = time.monotonic() + self._interval
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._cond.wait(remaining)
        k = min(len(self._buf), self._batch_size)
        return [self._buf.popleft() for _ in range(k)]

    def _send(self, batch: list[tuple[dict, Any]]) -> None:
        import requests  # lazy: keeps `import humanbound_firewall` light

        logs = []
        for record, result in batch:
            if result is not None and getattr(result, "tier", None) == _TIER3:
                try:
                    explanation = result.wait_explanation(timeout=_EXPLANATION_WAIT)
                    record["explanation"] = _text(explanation)
                except Exception:  # noqa: BLE001 - send what we have
                    pass
            # One record the API cannot take would cost the whole batch: drop it alone.
            try:
                json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except Exception as e:  # noqa: BLE001 - whatever makes it unsendable
                self.metrics.add_logs_dropped()
                self._warn_once(
                    f"record:{type(e).__name__}", f"log record not sendable ({e!r}); dropped"
                )
                continue
            logs.append(record)
        if not logs:
            return
        post = self._post or _requests_post
        body = {"logs": logs}
        delays = iter(_BACKOFF)
        while True:
            try:
                resp = post(self._url, json=body, headers=self._headers, timeout=_POST_TIMEOUT)
                status = int(resp.status_code)
                cause = f"HTTP {status}"
            except (requests.RequestException, OSError) as e:  # network errors are retried
                resp, status, cause = None, None, type(e).__name__
            # Anything else (a body that will not serialise, a bug) would fail again: it
            # propagates to _run, which drops the batch and counts it in logs_failed_batches.
            if status is not None and 200 <= status < 300:
                self.metrics.add_logs_sent(len(logs))
                with self._warn_lock:
                    self._warned.discard("402")  # warn again if billing fails later
                return
            if status is None or status == 429 or status >= 500:
                delay = next(delays, None)
                if delay is not None:
                    self._sleep(delay)
                    continue
                self.metrics.add_logs_failed_batch()
                self._warn_once(f"retry:{cause}", f"log upload failed ({cause}); batch dropped")
                return
            self.metrics.add_logs_failed_batch()
            if status in (401, 403):
                self._warn_once(
                    "auth", f"log upload rejected ({cause}); check the API key. Log sync stopped."
                )
                with self._cond:
                    self._stopped = True
                    self._buf.clear()
                    self._cond.notify_all()
                return
            if status == 402:
                self._warn_once("402", "log upload refused (HTTP 402): plan limit; batch dropped")
                return
            text = getattr(resp, "text", "")
            text = text[:200] if isinstance(text, str) else ""
            self._warn_once(f"{status}:{text}", f"log upload rejected ({cause}): {text}")

    def _warn_once(self, key: str, message: str) -> None:
        with self._warn_lock:
            if key in self._warned:
                return
            self._warned.add(key)
        logger.warning(message)

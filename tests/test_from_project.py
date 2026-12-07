# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026 Humanbound
"""Firewall.from_project, sync() and fetch_policy: the live project policy."""

import copy
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from humanbound_firewall import PolicySyncError
from humanbound_firewall.config import load_config
from humanbound_firewall.firewall import DEFAULT_API_URL, Firewall
from humanbound_firewall.sync import fetch_policy

FIXTURES = Path(__file__).parent / "fixtures"

DOC = {
    "name": "X",
    "scope": {"business": "b"},
    "intents": {"permitted": ["p"], "restricted": []},
    "_meta": {"policy_version": "abc123def456"},
}
DOC2 = {**DOC, "scope": {"business": "b2"}, "_meta": {"policy_version": "fff000"}}

FETCH = "humanbound_firewall.sync.fetch_policy"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "HUMANBOUND_API_URL",
        "HUMANBOUND_ON_SYNC_FAIL",
        "HUMANBOUND_FIREWALL_PROVIDER",
        "HUMANBOUND_FIREWALL_API_KEY",
        "HB_FIREWALL_PROVIDER",
        "HB_FIREWALL_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def _project(fetch_return=None, *, side_effect=None, **kwargs):
    """from_project with fetch_policy patched; no log sender unless asked."""
    kwargs.setdefault("sync_logs", False)
    mock = MagicMock(return_value=copy.deepcopy(DOC) if fetch_return is None else fetch_return)
    if side_effect is not None:
        mock.side_effect = side_effect
    with patch(FETCH, mock):
        fw = Firewall.from_project("p1", "k1", **kwargs)
    return fw, mock


def test_from_project_builds_from_fetched_policy():
    fw, mock = _project()
    assert fw.policy_version == "abc123def456"
    assert fw.config.business_scope == "b"
    assert fw.config.permitted_intents == ["p"]
    mock.assert_called_once_with("p1", "k1", DEFAULT_API_URL)


def test_settings_override_applied():
    fw, _ = _project(settings={"mode": "log", "timeout": 5})
    assert fw.config.mode == "log"
    assert fw.config.timeout == 5


def test_cache_written_atomically(tmp_path):
    cache = tmp_path / "sub" / "agent.yaml"
    cache.parent.mkdir()
    _project(cache_path=cache)
    assert cache.exists()
    assert load_config(cache).policy_version == "abc123def456"
    assert [p.name for p in cache.parent.iterdir()] == ["agent.yaml"]  # no temp file left


def test_cache_write_failure_only_warns(tmp_path, caplog):
    cache = tmp_path / "missing-dir" / "agent.yaml"
    with caplog.at_level(logging.WARNING):
        fw, _ = _project(cache_path=cache)
    assert fw.policy_version == "abc123def456"
    assert any("cache" in r.message for r in caplog.records)


def test_fetch_error_raises():
    with pytest.raises(PolicySyncError) as ei:
        _project(side_effect=PolicySyncError("boom", status=None))
    assert ei.value.status is None


def test_fallback_to_cache(tmp_path, caplog):
    cache = tmp_path / "agent.yaml"
    _project(cache_path=cache)
    with caplog.at_level(logging.WARNING, logger="humanbound_firewall"):
        fw, _ = _project(
            side_effect=PolicySyncError("down", status=503),
            cache_path=cache,
            on_sync_fail="fallback_to_cache",
            settings={"mode": "log"},
        )
    assert fw.policy_version == "abc123def456"
    assert fw.config.mode == "log"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "down" in warnings[0].getMessage()
    assert "abc123def456" in warnings[0].getMessage()


def test_fallback_without_cache_file_raises(tmp_path):
    with pytest.raises(PolicySyncError):
        _project(
            side_effect=PolicySyncError("down", status=None),
            cache_path=tmp_path / "nope.yaml",
            on_sync_fail="fallback_to_cache",
        )


def test_fallback_without_cache_path_is_value_error():
    mock = MagicMock()
    with patch(FETCH, mock), pytest.raises(ValueError):
        Firewall.from_project("p1", "k1", on_sync_fail="fallback_to_cache", sync_logs=False)
    mock.assert_not_called()


def test_unknown_on_sync_fail_is_value_error():
    mock = MagicMock()
    with patch(FETCH, mock), pytest.raises(ValueError):
        Firewall.from_project("p1", "k1", on_sync_fail="ignore", sync_logs=False)
    mock.assert_not_called()


def test_auth_error_always_raises(tmp_path):
    cache = tmp_path / "agent.yaml"
    _project(cache_path=cache)
    with pytest.raises(PolicySyncError) as ei:
        _project(
            side_effect=PolicySyncError("unauthorized", status=401),
            cache_path=cache,
            on_sync_fail="fallback_to_cache",
        )
    assert ei.value.status == 401


def test_env_on_sync_fail(monkeypatch, tmp_path):
    cache = tmp_path / "agent.yaml"
    _project(cache_path=cache)
    monkeypatch.setenv("HUMANBOUND_ON_SYNC_FAIL", "fallback_to_cache")
    fw, _ = _project(side_effect=PolicySyncError("down", status=None), cache_path=cache)
    assert fw.policy_version == "abc123def456"


def test_env_base_url(monkeypatch):
    monkeypatch.setenv("HUMANBOUND_API_URL", "https://env.example/api")
    get = MagicMock(return_value=MagicMock(status_code=200, json=lambda: copy.deepcopy(DOC)))
    real = fetch_policy

    def fake_fetch(*args, **kwargs):
        return real(*args, get=get, **kwargs)

    with patch(FETCH, fake_fetch):
        Firewall.from_project("p1", "k1", sync_logs=False)
    assert (
        get.call_args.args[0] == "https://env.example/api/projects/p1/guardrails/export/humanbound"
    )


def test_sync_logs_starts_sender():
    fw, _ = _project(sync_logs=True, base_url="https://x.example/api/")
    try:
        sender = fw._log_sender
        assert sender is not None
        assert sender._url == "https://x.example/api/firewall/p1"
        assert sender._headers == {"x-api-key": "k1"}
        assert sender.metrics is fw.metrics
    finally:
        fw.close()


def test_sync_returns_false_on_304():
    fw, _ = _project()
    with patch(FETCH, MagicMock(return_value=None)) as mock:
        assert fw.sync() is False
    assert fw.policy_version == "abc123def456"
    assert mock.call_args.kwargs["etag"] == "abc123def456"


def test_sync_swaps_policy_and_cache(tmp_path):
    cache = tmp_path / "agent.yaml"
    fw, _ = _project(cache_path=cache, settings={"mode": "log"})
    fw._cache.get_or_build(fw.config)
    with (
        patch.object(fw._cache, "invalidate", wraps=fw._cache.invalidate) as inv,
        patch(FETCH, MagicMock(return_value=copy.deepcopy(DOC2))),
    ):
        assert fw.sync() is True
    assert fw.policy_version == "fff000"
    assert fw.config.business_scope == "b2"
    assert fw.config.mode == "log"  # local settings survive a sync
    assert load_config(cache).policy_version == "fff000"
    inv.assert_called_once()


def test_sync_failure_keeps_policy(tmp_path):
    cache = tmp_path / "agent.yaml"
    fw, _ = _project(cache_path=cache, on_sync_fail="fallback_to_cache")
    with patch(FETCH, MagicMock(side_effect=PolicySyncError("down", status=None))):
        assert fw.sync() is False
    assert fw.policy_version == "abc123def456"

    fw2, _ = _project()
    with (
        patch(FETCH, MagicMock(side_effect=PolicySyncError("down", status=500))),
        pytest.raises(PolicySyncError),
    ):
        fw2.sync()
    assert fw2.policy_version == "abc123def456"


def test_sync_on_from_config_firewall_is_runtime_error(tmp_path):
    fw = Firewall.from_config(FIXTURES / "agent.yaml")
    with pytest.raises(RuntimeError):
        fw.sync()


def test_fetch_policy_sends_key_and_etag():
    resp = MagicMock(status_code=200)
    resp.json.return_value = DOC
    get = MagicMock(return_value=resp)
    assert fetch_policy("p1", "k1", "https://h/api/", etag="abc", get=get) == DOC
    get.assert_called_once_with(
        "https://h/api/projects/p1/guardrails/export/humanbound",
        headers={"x-api-key": "k1", "If-None-Match": '"abc"'},
        timeout=10,
    )


def test_fetch_policy_304_is_none():
    get = MagicMock(return_value=MagicMock(status_code=304))
    assert fetch_policy("p1", "k1", "https://h/api", etag="abc", get=get) is None


def test_fetch_policy_errors_carry_status():
    with pytest.raises(PolicySyncError) as ei:
        fetch_policy("p1", "k1", "https://h/api", get=MagicMock(side_effect=OSError("down")))
    assert ei.value.status is None

    with pytest.raises(PolicySyncError) as ei:
        fetch_policy(
            "p1", "k1", "https://h/api", get=MagicMock(return_value=MagicMock(status_code=403))
        )
    assert ei.value.status == 403

    bad = MagicMock(status_code=200)
    bad.json.side_effect = ValueError("not json")
    with pytest.raises(PolicySyncError) as ei:
        fetch_policy("p1", "k1", "https://h/api", get=MagicMock(return_value=bad))
    assert ei.value.status == 200


@pytest.mark.parametrize(
    "bad", [{"scope": "x"}, {"intents": ["a"]}, {"name": "X", "settings": ["a"]}]
)
def test_sync_wrong_shape_body_with_fallback_keeps_policy(tmp_path, bad):
    fw, _ = _project(cache_path=tmp_path / "agent.yaml", on_sync_fail="fallback_to_cache")
    with patch(FETCH, MagicMock(return_value=bad)):
        assert fw.sync() is False
    assert fw.policy_version == "abc123def456"


@pytest.mark.parametrize(
    "bad", [{"scope": "x"}, {"intents": ["a"]}, {"name": "X", "settings": ["a"]}]
)
def test_from_project_wrong_shape_body_falls_back_to_cache(tmp_path, bad):
    cache = tmp_path / "agent.yaml"
    _project(cache_path=cache)
    fw, _ = _project(fetch_return=bad, cache_path=cache, on_sync_fail="fallback_to_cache")
    assert fw.policy_version == "abc123def456"


def test_from_project_wrong_shape_body_raises_policy_sync_error():
    with pytest.raises(PolicySyncError):
        _project(fetch_return={"scope": "x"})


def test_bad_cache_file_is_policy_sync_error(tmp_path):
    cache = tmp_path / "agent.yaml"
    cache.write_text("scope: x\n")
    with pytest.raises(PolicySyncError):
        _project(
            side_effect=PolicySyncError("down", status=None),
            cache_path=cache,
            on_sync_fail="fallback_to_cache",
        )


def test_reload_config_refused_on_a_project_firewall(tmp_path):
    fw, _ = _project()
    path = tmp_path / "agent.yaml"
    path.write_text("name: Local\nscope: {business: local}\n")
    with pytest.raises(RuntimeError, match="follows a Humanbound project; call sync\\(\\) instead"):
        fw.reload_config(path)
    assert fw.policy_version == "abc123def456" and fw.config.business_scope == "b"


def test_reload_config_swaps_a_local_firewall_policy(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("name: A\nscope: {business: one}\n_meta: {policy_version: v1}\n")
    fw = Firewall.from_config(path)
    fw._cache.get_or_build(fw.config)
    path.write_text("name: A\nscope: {business: two}\n_meta: {policy_version: v2}\n")
    fw.reload_config(path)
    assert fw.config.business_scope == "two" and fw.policy_version == "v2"
    assert fw._cache._config_hash is None  # invalidated

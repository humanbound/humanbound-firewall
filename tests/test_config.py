# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024-2026 Humanbound
"""Tests for configuration loading."""

from pathlib import Path

import pytest

from humanbound_firewall.config import config_from_dict, load_config

FIXTURES = Path(__file__).parent / "fixtures"


class TestConfigLoading:
    def test_load_valid_config(self):
        config = load_config(FIXTURES / "agent.yaml")
        assert config.name == "Test Banking Agent"
        assert config.business_scope == "Online banking customer support for retail customers"
        assert len(config.permitted_intents) == 5
        assert len(config.restricted_intents) == 5
        assert config.timeout == 5
        assert config.mode == "block"
        assert len(config.few_shots) == 3
        assert config.few_shots[0]["verdict"] == "block"

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent.yaml")

    @pytest.mark.parametrize("key", ["session_window", "temperature"])
    def test_unused_setting_warns(self, tmp_path, key):
        """Parsed for compatibility, never used; removed in 0.4."""
        cfg = tmp_path / "agent.yaml"
        cfg.write_text(f"scope:\n  business: testing\nsettings:\n  {key}: 3\n")
        with pytest.warns(DeprecationWarning, match=f"settings.{key}.*has no effect"):
            load_config(cfg)

    def test_no_warning_without_unused_settings(self, tmp_path, recwarn):
        cfg = tmp_path / "agent.yaml"
        cfg.write_text("scope:\n  business: testing\nsettings:\n  mode: log\n")
        load_config(cfg)
        assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]

    def test_defaults_applied(self, tmp_path):
        minimal = tmp_path / "minimal.yaml"
        minimal.write_text("name: test\nscope:\n  business: testing\n")
        config = load_config(minimal)
        assert config.name == "test"
        assert config.timeout == 30  # room for reasoning judges
        assert config.mode == "block"
        assert config.session_window == 5
        assert config.permitted_intents == []
        assert config.restricted_intents == []


def test_the_default_judge_timeout_leaves_room_for_reasoning_models():
    """Reasoning judges answer in 5-15 s; a 5 s default turned about half of one provider's
    verdicts into timeouts, which fail-open deployments pass."""
    from humanbound_firewall.models import DEFAULT_JUDGE_TIMEOUT, AgentConfig

    assert DEFAULT_JUDGE_TIMEOUT >= 30
    assert AgentConfig().timeout == DEFAULT_JUDGE_TIMEOUT


def test_an_explicit_timeout_still_wins(tmp_path):
    cfg = tmp_path / "agent.yaml"
    cfg.write_text("scope:\n  business: testing\nsettings:\n  timeout: 8\n")
    assert load_config(cfg).timeout == 8


class TestConfigFromDict:
    def test_config_from_dict_matches_load_config(self):
        import yaml

        path = FIXTURES / "agent.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config_from_dict(data) == load_config(path)

    def test_policy_version_read_from_meta(self, tmp_path):
        p = tmp_path / "a.yaml"
        p.write_text("name: X\n_meta: {policy_version: abc123def456}\n")
        assert load_config(p).policy_version == "abc123def456"

    def test_policy_version_empty_when_no_meta(self):
        assert config_from_dict({"name": "X"}).policy_version == ""

    def test_config_from_dict_rejects_non_dict(self):
        with pytest.raises(ValueError, match="my-source"):
            config_from_dict(["nope"], source="my-source")

    def test_firewall_exposes_policy_version(self):
        from humanbound_firewall.firewall import Firewall

        cfg = config_from_dict({"name": "X", "_meta": {"policy_version": "v1"}})
        assert Firewall(cfg, lambda *a, **k: iter(())).policy_version == "v1"

    def test_deprecation_warning_points_at_caller_from_load_config(self, tmp_path):
        p = tmp_path / "a.yaml"
        p.write_text("name: X\nsettings: {temperature: 0.1}\n")
        with pytest.warns(DeprecationWarning, match="temperature") as w:
            load_config(p)
        assert w[0].filename == __file__

    def test_deprecation_warning_points_at_caller_from_config_from_dict(self):
        with pytest.warns(DeprecationWarning, match="temperature") as w:
            config_from_dict({"settings": {"temperature": 0.1}})
        assert w[0].filename == __file__

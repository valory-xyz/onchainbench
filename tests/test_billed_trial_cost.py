"""A trial on its own OpenRouter key records what that key was billed as its cost, read before the key is deleted."""

import json
import subprocess
import types

import pytest

from onchainbench import arms as A
from onchainbench import run as R


def _fake_t(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    (ws / ".mcp.json").write_text("{}")
    fc = types.SimpleNamespace(
        mcp_json=lambda: {
            "mcpServers": {"pearl-connect": {"url": "http://x/mcp/", "headers": {"Authorization": "Bearer tok"}}}
        }
    )
    return types.SimpleNamespace(ws=ws, fc=fc, data={}, chain="gnosis")


class FakeKeys:
    """OpenRouter's key API: creating a key, reading it (usage readings in turn, or an error), deleting it."""

    def __init__(self, *usage, byok=0.0):
        self.usage, self.byok, self.calls = list(usage), byok, []

    def __call__(self, method, url, token, body=None):
        self.calls.append((method, url))
        if method == "POST":
            return {"key": "sk-trial", "data": {"hash": "h1"}}
        if method == "GET":
            u = self.usage.pop(0) if len(self.usage) > 1 else self.usage[0]
            if isinstance(u, Exception):
                raise u
            return {"data": {"usage": u, "byok_usage": self.byok}}
        return {}


@pytest.fixture
def keyed(monkeypatch):
    """A provisioning key and a fake key API; no real waits."""
    monkeypatch.setenv("OPENROUTER_PROVISIONING_KEY", "prov")
    monkeypatch.setattr(A.time, "sleep", lambda s: None)

    def use(*usage, byok=0.0):
        api = FakeKeys(*usage, byok=byok)
        monkeypatch.setattr(A, "_or_api", api)
        return api

    return use


def _key_with(tmp_path, cost=0.0, calls=0):
    stats = A.Stats(model_calls=calls, cost_usd=cost)
    stats.extra["cost_source"] = "estimate"
    return A.TrialKey(_fake_t(tmp_path)), stats


def test_billed_usage_is_the_trials_cost_on_close(tmp_path, keyed):
    api = keyed(0.5, byok=0.25)
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.75  # credit usage plus BYOK usage, which the key's limit counts too
    assert stats.extra == {
        "cost_source": "billed",
        "cost_usd_reported": 0.4,
        "cost_estimated": False,
    }
    gets = [u for m, u in api.calls if m == "GET"]
    assert gets == [f"{A.OR_KEYS_URL}/h1"] * 2  # read until two readings agree
    assert api.calls[-1] == ("DELETE", f"{A.OR_KEYS_URL}/h1")  # deleted after it was read
    key.close(stats)  # once only: the cost stays
    assert stats.cost_usd == 0.75 and len(api.calls) == 4


def test_lagging_usage_is_polled_until_it_stops_changing(tmp_path, keyed):
    api = keyed(0.1, 0.3, 0.42, 0.42)
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.42 and "cost_billed_partial" not in stats.extra
    assert sum(1 for m, _ in api.calls if m == "GET") == 4


def test_usage_still_rising_at_the_bound_is_a_lower_bound(tmp_path, keyed, monkeypatch):
    monkeypatch.setattr(A, "BILL_SETTLE_S", (0, 2))
    api = keyed(0.1, 0.2, 0.3, 0.4)
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    # the reading (0.3) is below the harness's figure: the harness's figure wins, estimated
    assert stats.cost_usd == 0.4 and stats.extra["cost_billed_partial"] == 0.3
    assert stats.extra["cost_source"] == "estimate" and stats.extra["cost_estimated"] is True
    assert stats.extra["cost_usd_reported"] == 0.4
    assert sum(1 for m, _ in api.calls if m == "GET") == 3  # bounded: the first reading and two more
    keyed(0.5, 0.6, 0.7, 0.8)  # the reading (0.7) is above it: the reading wins, still estimated
    key, stats = _key_with(tmp_path / "b", cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.7 and stats.extra["cost_billed_partial"] == 0.7
    assert stats.extra["cost_source"] == "billed" and stats.extra["cost_estimated"] is True


def test_a_failed_reading_after_the_first_keeps_the_first(tmp_path, keyed):
    keyed(0.3, OSError("offline"))
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.3 and stats.extra["cost_source"] == "billed"


def test_a_failing_read_falls_back_to_the_harness_figure(tmp_path, keyed):
    api = keyed(OSError("offline"))
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.4 and stats.extra["cost_source"] == "estimate"
    assert stats.extra["cost_estimated"] is True and stats.extra["cost_usd_reported"] == 0.4
    assert api.calls[-1][0] == "DELETE"  # the key is deleted anyway


def test_zero_billed_after_model_calls_is_not_taken(tmp_path, keyed):
    keyed(0.0)  # OpenRouter hasn't counted the calls yet: the harness's figure, marked estimated
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.4 and stats.extra["cost_estimated"] is True
    keyed(0.0)  # no model call: billed $0 is the cost
    key, stats = _key_with(tmp_path / "b")
    key.close(stats)
    assert stats.cost_usd == 0.0 and stats.extra["cost_source"] == "billed"


def test_without_a_provisioning_key_the_harness_figure_is_estimated(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_PROVISIONING_KEY", raising=False)
    monkeypatch.setattr(A, "_or_api", lambda *a, **k: pytest.fail("no key API without a provisioning key"))
    key, stats = _key_with(tmp_path, cost=0.4, calls=3)
    key.close(stats)
    assert stats.cost_usd == 0.4 and stats.extra["cost_estimated"] is True
    assert stats.extra["cost_source"] == "estimate"


def _killed(monkeypatch, partial):
    def run(cmd, **k):
        raise subprocess.TimeoutExpired(cmd, k.get("timeout") or 1, output=partial)

    monkeypatch.setattr(A.subprocess, "run", run)


def test_a_killed_codex_turn_with_no_usage_event_gets_the_billed_cost(tmp_path, keyed, monkeypatch):
    keyed(0.37)
    s = A.CodexSession(_fake_t(tmp_path), "openrouter/x/y")
    item = {"id": "c1", "type": "command_execution", "command": "ls"}
    _killed(monkeypatch, json.dumps({"type": "item.started", "item": item}))  # no turn.completed: no usage
    s.send("x")
    assert s.stats.cost_usd == 0 and s.stats.model_calls == 1
    st = s.close()
    assert st.cost_usd == 0.37 and st.extra["cost_source"] == "billed" and st.extra["cost_usd_reported"] == 0


def test_a_killed_hermes_turn_with_no_result_event_gets_the_billed_cost(tmp_path, keyed, monkeypatch):
    keyed(0.21)
    monkeypatch.setattr(A, "stop_home_processes", lambda home: [])
    s = A.HermesSession(_fake_t(tmp_path), "hermes", "openrouter/x/y", 30)
    _killed(monkeypatch, json.dumps({"type": "text", "text": "Looking at the safe"}))  # no closing `result`
    s.send("x")
    assert s.stats.cost_usd == 0 and s.stats.model_calls == 1
    st = s.close()
    assert st.cost_usd == 0.21 and st.extra["cost_source"] == "billed" and st.extra["cost_estimated"] is False


def test_session_result_says_whether_the_cost_is_estimated(tmp_path):
    t = types.SimpleNamespace(persona=None)
    s = types.SimpleNamespace()
    billed = A.Stats(cost_usd=0.5, extra={"cost_source": "billed"})
    assert R.session_result(s, billed, t, [], 1, 1, [])["cost_estimated"] is False
    harness = A.Stats(cost_usd=0.5, extra={"cost_source": "harness"})  # Claude Code: no key of its own
    assert R.session_result(s, harness, t, [], 1, 1, [])["cost_estimated"] is True
    kept = A.Stats(cost_usd=0.5, extra={"cost_source": "estimate", "cost_estimated": True})
    assert R.session_result(s, kept, t, [], 1, 1, [])["cost_estimated"] is True

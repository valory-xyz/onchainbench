"""`run --doctor`: one line per setup check, with its fix, and an exit code that says whether the selected arms can run.
Every check's network call, subprocess and RPC is faked here."""

import io
import json
import re
import sys
import urllib.error
from pathlib import Path

import pytest

from onchainbench import arms as A
from onchainbench import connect_impl, evm, isolation, tasks
from onchainbench import doctor as D
from onchainbench import run as R
from onchainbench.forks import FORK_CHAINS

ROOT = Path(__file__).resolve().parents[1]
KEYED = "https://archive.example.org/v2/sk-secret-123?apikey=abc456"
# the run's own harness checks, which conftest fakes for every test (taken here, at import, before it does)
REAL_HARNESS_CHECKS = {"harness_preflight": R.harness_preflight, "harness_versions": R.harness_versions}


@pytest.fixture(autouse=True)
def _real_harness_checks(monkeypatch):
    """The doctor reuses the run's harness checks: here they run for real, over faked arms."""
    for name, f in REAL_HARNESS_CHECKS.items():
        monkeypatch.setattr(R, name, f)


def statuses(checks):
    return [c.status for c in checks]


def test_line_aligns_the_status_and_adds_the_fix_only_on_a_failure():
    assert D.Check(D.OK, "anvil anvil/v1.9.0").line() == "ok    anvil anvil/v1.9.0"
    assert D.Check(D.FAIL, "x", "do y").line() == "FAIL  x -> do y"


# ---- python, venv, dependencies, extras ----------------------------------------------------------
def test_python_venv_and_dependencies_pass(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/v/.venv")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(R, "python_packages", lambda: {"python": "3.12.0", "pyyaml": "6.0"})
    got = D.python_checks()
    assert statuses(got) == [D.OK, D.OK, D.OK]
    assert got[1].what == "venv /v/.venv" and got[2].what == "dependencies installed"


def test_an_old_python_no_venv_and_a_missing_dependency_each_say_the_fix(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 10, 4))
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    monkeypatch.setattr(R, "python_packages", lambda: {"python": "3.10.4", "zstandard": None, "eth-abi": None})
    py, venv, deps = D.python_checks()
    assert py.status == D.FAIL and "needs 3.11 or later" in py.what and "uv venv" in py.fix
    assert venv.status == D.WARN and venv.what == "not in a virtual environment"
    assert (
        deps.status == D.FAIL and deps.what == "dependencies missing: eth-abi, zstandard" and "pip install" in deps.fix
    )


def test_extras_none_for_the_bench_copy_and_the_connect_extra_for_its_impl(monkeypatch):
    assert D.extras_check(connect_impl.BENCH).status == D.OK
    monkeypatch.setattr(connect_impl, "refusal", lambda impl: "the connect package isn't installed")
    bad = D.extras_check(connect_impl.CONNECT)
    assert bad.status == D.FAIL and "isn't installed" in bad.what and '".[dev,connect]"' in bad.fix
    monkeypatch.setattr(connect_impl, "refusal", lambda impl: None)
    assert D.extras_check(connect_impl.CONNECT) == D.Check(D.OK, "extras: connect installed (--connect-impl connect)")


# ---- anvil -------------------------------------------------------------------------------------------
def test_anvil_missing_silent_pinned_and_another_build(monkeypatch, tmp_path):
    monkeypatch.setattr(evm, "anvil_bin", lambda: str(tmp_path / "anvil"))
    missing = D.anvil_check()
    assert (
        missing.status == D.FAIL and missing.what == "anvil not found" and "foundryup --install v1.9.0" in missing.fix
    )
    (tmp_path / "anvil").write_text("")
    for version, status in [(None, D.FAIL), ("anvil/v1.9.0", D.OK), ("anvil/v1.5.1", D.WARN)]:
        monkeypatch.setattr(evm, "anvil_version", lambda timeout, v=version: v)
        assert D.anvil_check().status == status
    assert D.anvil_check().line() == "WARN  anvil anvil/v1.5.1 (pinned v1.9.0) -> foundryup --install v1.9.0"


def test_the_anvil_pin_is_the_build_ci_installs():
    workflow = (ROOT / ".github" / "workflows" / "check.yml").read_text()
    pins = set(re.findall(r"version: (v\d+\.\d+\.\d+)", workflow))
    assert pins == {D.ANVIL_PIN}


# ---- fork upstreams ---------------------------------------------------------------------------------
class Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(answer, seen=None):
    def urlopen(req, timeout):
        if seen is not None:
            seen.append((req, timeout))
        return Answer(json.dumps(answer).encode())

    return urlopen


def test_host_and_redaction_never_show_a_urls_path_or_query():
    assert D.host(KEYED) == "archive.example.org" and D.host("not a url") == "?"
    msg = D._redacted(f"failed at {KEYED}; path v2/sk-secret-123 and apikey=abc456", KEYED)
    assert "sk-secret" not in msg and "abc456" not in msg and "archive.example.org" in msg


def test_balance_at_sends_one_get_balance_at_the_block(monkeypatch):
    seen = []
    monkeypatch.setattr(D.urllib.request, "urlopen", fake_urlopen({"result": "0x0"}, seen=seen))
    D.balance_at("https://rpc.example", "0xabc", 255)
    req, timeout = seen[0]
    assert json.loads(req.data)["method"] == "eth_getBalance" and json.loads(req.data)["params"] == ["0xabc", "0xff"]
    assert timeout == D.RPC_SECONDS and req.get_header("User-agent") == "onchainbench-doctor"
    monkeypatch.setattr(D.urllib.request, "urlopen", fake_urlopen({"error": {"message": "missing trie node"}}))
    with pytest.raises(RuntimeError, match="missing trie node"):
        D.balance_at("https://rpc.example", "0xabc", 1)
    monkeypatch.setattr(D.urllib.request, "urlopen", fake_urlopen({"id": 1}))
    with pytest.raises(RuntimeError, match="'id': 1"):
        D.balance_at("https://rpc.example", "0xabc", 1)


def test_a_fork_upstream_that_serves_the_block_passes(monkeypatch):
    monkeypatch.delenv("FORK_RPC_GNOSIS", raising=False)
    monkeypatch.setattr(D, "balance_at", lambda url, address, block: None)
    got = D.fork_check(FORK_CHAINS["gnosis"])
    assert got == D.Check(D.OK, "gnosis fork upstream rpc.gnosischain.com (default) at block 49193000")


def test_a_failing_upstream_names_the_env_var_and_never_its_key(monkeypatch):
    monkeypatch.setenv("FORK_RPC_BASE", KEYED)

    def refuse(url, address, block):
        raise urllib.error.URLError(f"no route to {url}")

    monkeypatch.setattr(D, "balance_at", refuse)
    got = D.fork_check(FORK_CHAINS["base"])
    assert got.status == D.FAIL and "archive.example.org (FORK_RPC_BASE)" in got.what
    assert "sk-secret" not in got.line() and "abc456" not in got.line()
    assert got.fix.startswith("set FORK_RPC_BASE to an archive RPC")


def test_a_chain_without_an_upstream_says_how_to_set_one(monkeypatch):
    monkeypatch.setenv("FORK_RPC_MODE", "")
    chain = FORK_CHAINS["mode"]
    monkeypatch.setattr(chain, "rpc", "")
    got = D.fork_check(chain)
    assert got.status == D.FAIL and got.what == "mode fork upstream: none configured" and "FORK_RPC_MODE" in got.fix


def test_every_chain_is_checked_in_forks_order(monkeypatch):
    monkeypatch.setattr(D, "fork_check", lambda c: D.Check(D.OK, c.name))
    assert [c.what for c in D.fork_checks()] == list(FORK_CHAINS)
    assert D.fork_checks([]) == []


# ---- the judges' key ---------------------------------------------------------------------------------
def test_the_key_is_checked_never_called_and_never_printed(monkeypatch):
    monkeypatch.setattr(R, "preflight_call", lambda m: pytest.fail("the doctor made a paid call"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert D.judge_check(["oracle"]).what.startswith("OPENROUTER_API_KEY not set (scripted arms only")
    model = ["codex:openrouter/x/y"]
    bad = D.judge_check(model)
    assert bad.status == D.FAIL and "set OPENROUTER_API_KEY in .env" in bad.fix and "--no-judges" in bad.fix
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-very-secret")
    good = D.judge_check(model)
    assert good.status == D.OK and "paid" in good.what and "very-secret" not in good.line()
    assert "very-secret" not in D.judge_check(["oracle"]).line()


# ---- arms ---------------------------------------------------------------------------------------------
def test_scripted_arms_resolve_at_the_benchs_version():
    got = D.arm_checks(["oracle", "null"])
    assert statuses(got) == [D.OK, D.OK] and got[0].what.startswith("arm oracle: ")


def test_an_unknown_or_uninstalled_arm_says_the_fix(monkeypatch):
    monkeypatch.setattr(A, "harness_problem", lambda kind: None if kind in A.SCRIPTED_ARMS else "its CLI isn't here")
    unknown, missing = D.arm_checks(["bogus:m", "codex:openrouter/x/y"])
    assert unknown.status == D.FAIL and "unknown kind 'bogus'" in unknown.what and "CONTRIBUTING" in unknown.fix
    assert missing.what == "arm codex:openrouter/x/y: its CLI isn't here"
    assert missing.fix == "install it with scripts/install-arms.sh --for codex:openrouter/x/y"


def test_a_harness_problem_without_an_install_hint_points_at_contributing(monkeypatch):
    monkeypatch.setattr(R, "harness_preflight", lambda arms: [f"{arms[0]}: broken"])
    assert D.arm_checks(["oracle"]) == [D.Check(D.FAIL, "arm oracle: broken", "see CONTRIBUTING.md")]


def test_hermes_needs_its_mcp_extra(monkeypatch):
    monkeypatch.setattr(A, "harness_problem", lambda kind: None)
    monkeypatch.setattr(A, "hermes_mcp_problem", lambda: "its venv lacks the `mcp` extra")
    (got,) = D.arm_checks(["hermes:openrouter/x/y"])
    assert got.status == D.FAIL and "mcp" in got.what and "install-arms.sh --for" in got.fix


def test_an_unreadable_version_fails_the_arm(monkeypatch):
    monkeypatch.setattr(A, "harness_problem", lambda kind: None)
    monkeypatch.setattr(A, "hermes_mcp_problem", lambda: None)

    def version(kind):
        if kind == "codex":
            raise RuntimeError("`codex --version` failed (exit 1)")
        return "hermes v1"

    monkeypatch.setattr(A, "harness_version", version)
    codex, hermes = D.arm_checks(["codex:openrouter/x/y", "hermes:openrouter/x/y"])
    assert codex.status == D.FAIL and "--version` failed" in codex.what and "install-arms.sh" in codex.fix
    assert hermes == D.Check(D.OK, "arm hermes:openrouter/x/y: hermes v1")
    monkeypatch.setattr(R, "harness_versions", lambda arms: ({}, [f"{arms[0]}: unreadable"]))
    assert D.arm_checks(["oracle"]) == [D.Check(D.FAIL, "arm oracle: unreadable", "see CONTRIBUTING.md")]


# ---- held-out set, isolation ------------------------------------------------------------------------
def test_the_heldout_set_is_reported_present_or_absent_only(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "heldout_dir", lambda: tmp_path)
    assert D.heldout_check() == D.Check(D.INFO, "held-out set: present")
    monkeypatch.setattr(tasks, "heldout_dir", lambda: None)
    assert D.heldout_check().what.startswith("held-out set: absent")


def test_isolation_is_skipped_off_linux(monkeypatch):
    monkeypatch.setattr(D.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(isolation, "problems", lambda workers: pytest.fail("probed off Linux"))
    assert D.isolation_check().status == D.SKIP


def test_isolation_on_linux_uses_its_own_preflight(monkeypatch):
    monkeypatch.setattr(D.platform, "system", lambda: "Linux")
    monkeypatch.setattr(isolation, "problems", lambda workers: [])
    assert D.isolation_check() == D.Check(D.OK, "agent isolation: available")
    monkeypatch.setattr(isolation, "problems", lambda workers: ["0 agent users for 1 workers"])
    monkeypatch.delenv(isolation.FLAG, raising=False)
    assert D.isolation_check().status == D.WARN  # not requested: runs go unisolated
    monkeypatch.setenv(isolation.FLAG, "1")
    assert D.isolation_check().status == D.FAIL  # requested, and the run would refuse

    def boom(workers):
        raise OSError("no sudo")

    monkeypatch.setattr(isolation, "problems", boom)
    assert "OSError: no sudo" in D.isolation_check().what


# ---- the whole doctor --------------------------------------------------------------------------------
def fake_all(monkeypatch, failing=False):
    monkeypatch.setattr(D, "python_checks", lambda: [D.Check(D.OK, "python")])
    monkeypatch.setattr(D, "extras_check", lambda impl: D.Check(D.OK, f"extras {impl}"))
    monkeypatch.setattr(D, "anvil_check", lambda: D.Check(D.WARN, "anvil", "foundryup"))
    monkeypatch.setattr(D, "fork_checks", lambda: [D.Check(D.FAIL if failing else D.OK, "gnosis", "set it")])
    monkeypatch.setattr(D, "judge_check", lambda arms: D.Check(D.OK, "key"))
    monkeypatch.setattr(D, "arm_checks", lambda arms: [D.Check(D.OK, f"arm {a}") for a in arms])
    monkeypatch.setattr(D, "heldout_check", lambda: D.Check(D.INFO, "held-out"))
    monkeypatch.setattr(D, "isolation_check", lambda: D.Check(D.SKIP, "isolation"))


def test_checks_run_in_order_and_warnings_dont_fail(monkeypatch, capsys):
    fake_all(monkeypatch)
    assert [c.what for c in D.checks(["oracle"])] == [
        "python",
        "extras bench",
        "anvil",
        "gnosis",
        "key",
        "arm oracle",
        "held-out",
        "isolation",
    ]
    assert D.main(["oracle"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "ready: every check the selected arms need passed"


def test_a_failure_exits_one(monkeypatch, capsys):
    fake_all(monkeypatch, failing=True)
    assert D.main(["oracle"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert "FAIL  gnosis -> set it" in out and out[-1] == "1 check(s) failed"


def test_run_doctor_parses_the_flag_and_runs_no_trial(monkeypatch):
    seen = []
    monkeypatch.setattr(D, "main", lambda arms, impl: seen.append((arms, impl)) or 7)
    monkeypatch.setattr(R, "pick", lambda a: pytest.fail("the doctor selected tasks"))
    assert R.main(["--doctor"]) == 7
    assert R.main(["--doctor", "--arms", "oracle,codex:m", "--connect-impl", "connect"]) == 7
    assert seen == [(["oracle", "null", "cheater"], connect_impl.BENCH), (["oracle", "codex:m"], connect_impl.CONNECT)]

"""`run --doctor`: one line per setup check, with its fix, and an exit code that says whether the selected arms can run.
Every check's network call, subprocess and RPC is faked here."""

import base64
import http.client
import http.server
import importlib.metadata
import io
import json
import sys
import threading
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from onchainbench import arms as A
from onchainbench import connect_impl, evm, isolation, pricing, redact, tasks
from onchainbench import doctor as D
from onchainbench import run as R
from onchainbench.forks import FORK_CHAINS

ROOT = Path(__file__).resolve().parents[1]
KEYED = "https://archive.example.org/v2/sk-secret-123?apikey=abc456"
# the run's own harness checks, which conftest fakes for every test (taken here, at import, before it does)
REAL_HARNESS_CHECKS = {"harness_preflight": R.harness_preflight, "harness_versions": R.harness_versions}


@pytest.fixture(autouse=True)
def _real_harness_checks(monkeypatch):
    """The doctor reuses the run's harness checks: here they run for real, over faked arms. Every model is priced
    unless a test says otherwise (pricing has its own tests)."""
    for name, f in REAL_HARNESS_CHECKS.items():
        monkeypatch.setattr(R, name, f)
    monkeypatch.setattr(pricing, "register_price", bool)  # any model given has a price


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
    assert statuses(got) == [D.OK, D.OK, D.OK, D.OK]
    assert got[1].what == "venv /v/.venv" and got[2].what == "dependencies installed"
    assert got[3].what == f"connect {connect_impl.PINNED}"


def test_another_connect_version_fails_the_doctor_and_refuses_the_run(monkeypatch, capsys):
    """Trials on another Connect than the pinned one never start: the doctor says so, and a run stops before
    its first trial."""
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.1.24")
    why = connect_impl.install_problem()
    assert (
        why == f"olas-connect 0.1.24 is installed, and the bench pins {connect_impl.PINNED}: {connect_impl.REINSTALL}"
    )
    assert D.python_checks()[-1] == D.Check(D.FAIL, why, D.INSTALL_FIX)
    monkeypatch.setattr(R, "pick", lambda a: pytest.fail("a run on the wrong Connect selected tasks"))
    assert R.main(["--arms", "oracle", "--run", "never"]) == 2
    assert f"refusing to run: {why}" in capsys.readouterr().out


def test_a_missing_connect_package_fails_the_doctor_and_refuses_the_run(monkeypatch, capsys):
    def missing(module=None):
        raise connect_impl.ConnectNotWired(connect_impl.NO_PACKAGE)

    monkeypatch.setattr(connect_impl, "package", missing)
    assert connect_impl.install_problem() == connect_impl.NO_PACKAGE
    assert D.python_checks()[-1].status == D.FAIL
    assert R.main(["--arms", "oracle", "--run", "never"]) == 2
    assert "refusing to run: the connect package (olas-connect) is not installed" in capsys.readouterr().out


def test_the_pinned_connect_is_pyprojects_pin():
    text = (ROOT / "pyproject.toml").read_text()
    assert f'"olas-connect=={connect_impl.PINNED}"' in text


def test_an_old_python_no_venv_and_a_missing_dependency_each_say_the_fix(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 10, 4))
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    monkeypatch.setattr(R, "python_packages", lambda: {"python": "3.10.4", "zstandard": None, "eth-abi": None})
    py, venv, deps, _ = D.python_checks()
    assert py.status == D.FAIL and "needs 3.11 or later" in py.what and "uv venv" in py.fix
    assert venv.status == D.WARN and venv.what == "not in a virtual environment"
    assert (
        deps.status == D.FAIL and deps.what == "dependencies missing: eth-abi, zstandard" and "pip install" in deps.fix
    )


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
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "check.yml").read_text())
    steps = [s for job in workflow["jobs"].values() for s in job.get("steps", [])]
    pins = {s["with"]["version"] for s in steps if s.get("uses", "").startswith("foundry-rs/foundry-toolchain@")}
    assert pins == {D.ANVIL_PIN}


def test_the_python_minimum_is_pyprojects():
    requires = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["requires-python"]
    assert requires == ">=" + ".".join(map(str, D.MIN_PYTHON))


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
    assert D.host(KEYED) == "archive.example.org" and D.host("not a url") == "<unparseable URL>"
    msg = redact.upstream_text(f"failed at {KEYED}; path v2/sk-secret-123 and apikey=abc456", KEYED)
    assert msg == "failed at archive.example.org; path [redacted] and [redacted]"


@pytest.mark.parametrize(
    "url, password",
    [
        ("https://bob:pw42@h.example/rpc", "pw42"),  # short: no minimum length for a URL's parts
        ("https://bob:p%40ss99@h.example/rpc", "p@ss99"),  # percent-encoded, printed decoded
        ("https://bob:p%40ss99@h.example/rpc", "p%40ss99"),  # or as written
        ("https://:pw42only@h.example/rpc", "pw42only"),  # a password and no user name
    ],
)
def test_a_password_however_short_or_encoded_is_never_printed(monkeypatch, url, password):
    line = fail_with(monkeypatch, url, RuntimeError(f"bad credentials {password} for {url}"))
    assert password not in line and "h.example" in line


@pytest.mark.parametrize(
    "url",
    [
        "https://bob:QZ/xk1234@h.example/rpc",  # '/' in the password: 'QZ' would be the port, the rest the path
        "https://bob:QZ?xk1234@h.example/rpc",  # '?'
        "https://bob:QZ#xk1234@h.example/rpc",  # '#'
        "https://bob:QZ:xk1234@h.example:x/rpc",  # a port that isn't one
        "ws://bob:QZxk1234@h.example/rpc",  # not http(s)
    ],
)
def test_a_url_that_cant_be_cut_safely_shows_no_part_of_it(monkeypatch, url):
    monkeypatch.setenv("FORK_RPC_BASE", url)
    monkeypatch.setattr(D, "_open", lambda req, timeout: pytest.fail("sent to an unparseable URL"))
    got = D.fork_check(FORK_CHAINS["base"])
    assert got.what == "base fork upstream <unparseable FORK_RPC_BASE> can't be read safely"
    assert "percent-encode" in got.fix and not any(p in got.line() for p in ("QZ", "xk1234", "bob", "h.example"))
    with pytest.raises(RuntimeError, match=r"^<unparseable URL>: percent-encode"):
        D._request(url)


def test_an_unencoded_at_sign_in_the_password_and_the_echoed_basic_value_are_redacted(monkeypatch):
    url = "https://bob:p@ss99@h.example/rpc"  # the last '@' ends the userinfo, as urllib reads it
    basic = base64.b64encode(b"bob:p@ss99").decode()
    line = fail_with(monkeypatch, url, RuntimeError(f"401 for p@ss99 (Authorization: Basic {basic})"))
    assert "p@ss99" not in line and basic not in line and "fork upstream h.example" in line


def test_balance_at_sends_one_get_balance_at_the_block(monkeypatch):
    seen = []
    monkeypatch.setattr(D, "_open", fake_urlopen({"result": "0x0"}, seen=seen))
    D.balance_at("https://rpc.example", "0xabc", 255)
    req, timeout = seen[0]
    assert json.loads(req.data)["method"] == "eth_getBalance" and json.loads(req.data)["params"] == ["0xabc", "0xff"]
    assert timeout == D.RPC_SECONDS and req.get_header("User-agent") == "onchainbench-doctor"
    monkeypatch.setattr(D, "_open", fake_urlopen({"error": {"message": "missing trie node"}}))
    with pytest.raises(RuntimeError, match="missing trie node"):
        D.balance_at("https://rpc.example", "0xabc", 1)
    monkeypatch.setattr(D, "_open", fake_urlopen({"id": 1}))
    with pytest.raises(RuntimeError, match="'id': 1"):
        D.balance_at("https://rpc.example", "0xabc", 1)


@pytest.mark.parametrize(
    "answer, why",
    [
        ({"error": "unauthorized"}, "RuntimeError: unauthorized"),  # an error that is a string
        ([{"result": "0x0"}], "RuntimeError: not a JSON-RPC answer: a JSON list"),
        ("ok", "RuntimeError: not a JSON-RPC answer: a JSON str"),
    ],
)
def test_an_answer_of_another_shape_fails_the_chain(monkeypatch, answer, why):
    monkeypatch.delenv("FORK_RPC_GNOSIS", raising=False)
    monkeypatch.setattr(D, "_open", fake_urlopen(answer))
    got = D.fork_check(FORK_CHAINS["gnosis"])
    assert got.status == D.FAIL and got.what.endswith(why)


def test_a_truncated_answer_fails_the_chain(monkeypatch):
    def truncated(req, timeout):
        raise http.client.IncompleteRead(b'{"jsonrpc"', 184)

    monkeypatch.delenv("FORK_RPC_GNOSIS", raising=False)
    monkeypatch.setattr(D, "_open", truncated)
    got = D.fork_check(FORK_CHAINS["gnosis"])
    assert got.status == D.FAIL and "IncompleteRead" in got.what


def test_userinfo_goes_in_a_header_like_the_run_and_never_in_the_line(monkeypatch):
    seen = []
    monkeypatch.setenv("FORK_RPC_BASE", "https://alice:PASSWORD9876@archive.example.org:8545/rpc")
    monkeypatch.setattr(D, "_open", fake_urlopen({"result": "0x1"}, seen=seen))
    got = D.fork_check(FORK_CHAINS["base"])
    req = seen[0][0]
    assert got.status == D.OK and "PASSWORD9876" not in got.line() and "alice" not in got.line()
    assert req.full_url == "https://archive.example.org:8545/rpc"
    assert req.get_header("Authorization") == "Basic " + base64.b64encode(b"alice:PASSWORD9876").decode()
    assert D._request("https://h.example/x") == ("https://h.example/x", {"Content-Type": "application/json", **D.UA})


def fail_with(monkeypatch, url, error):
    monkeypatch.setenv("FORK_RPC_BASE", url)

    def urlopen(req, timeout):
        raise error

    monkeypatch.setattr(D, "_open", urlopen)
    got = D.fork_check(FORK_CHAINS["base"])
    assert got.status == D.FAIL
    return got.line()


def test_a_password_a_bare_echoed_key_and_a_url_with_a_space_are_never_printed(monkeypatch):
    line = fail_with(
        monkeypatch,
        "https://u:PASSWORD9876@h.example/x",
        http.client.InvalidURL("nonnumeric port: 'PASSWORD9876@h.example'"),
    )
    assert "PASSWORD9876" not in line  # every part is redacted, the one-letter user name too
    line = fail_with(
        monkeypatch,
        "https://h.example/v3/SUPERSECRETKEY",
        RuntimeError("invalid key SUPERSECRETKEY for project"),
    )
    assert "SUPERSECRETKEY" not in line and "invalid key [redacted] for project" in line
    line = fail_with(
        monkeypatch,
        "https://h.example/v3/SECRET KEY 42?token=TOKENVALUE77",
        http.client.InvalidURL("URL can't contain control characters. '/v3/SECRET KEY 42?token=TOKENVALUE77'"),
    )
    assert "SECRET KEY 42" not in line and "TOKENVALUE77" not in line


@pytest.mark.parametrize("ws", ["\t", "\n", "\r"])
def test_a_url_with_a_tab_or_line_break_is_redacted_as_written(monkeypatch, ws):
    """urlsplit drops tabs and line breaks (a pasted env line); http.client's InvalidURL quotes the path as written."""
    url = f"https://h.example/v3/KEYPART{ws}ONE99?token=TOK{ws}VALUE77"
    raw = url.partition("h.example")[2]
    line = fail_with(monkeypatch, url, http.client.InvalidURL(f"URL can't contain control characters. {raw!r}"))
    assert not any(p in line for p in ("KEYPART", "ONE99", "TOK", "VALUE77"))


def test_the_doctor_uses_no_proxy_like_the_relay(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:3128")
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:3128")
    assert any(h.proxies for h in urllib.request.build_opener().handlers if isinstance(h, urllib.request.ProxyHandler))
    for opener in (D._opener(), D._OPENER):
        assert not any(getattr(h, "proxies", None) for h in opener.handlers)


def test_a_key_cut_at_the_length_limit_is_redacted_first(monkeypatch):
    key = "CUTKEY0123456789ABCDEF"
    pad = "x" * (D.ERROR_CHARS - len("RuntimeError: ") - 6)  # the key straddles the cut
    line = fail_with(monkeypatch, f"https://h.example/{key}", RuntimeError(pad + key))
    assert "CUTKEY" not in line


def test_the_fork_check_has_a_wall_clock_deadline_on_daemon_threads(monkeypatch):
    release, daemon = threading.Event(), []

    def slow(chain):
        daemon.append(threading.current_thread().daemon)  # never joined at exit: a trickling upstream can't hold it
        release.wait(5)
        return D.Check(D.OK, chain.name)

    monkeypatch.setattr(D, "fork_check", slow)
    try:
        (got,) = D.fork_checks([FORK_CHAINS["gnosis"]], deadline=0.05)
    finally:
        release.set()
    assert got.status == D.FAIL and got.what == "gnosis fork upstream rpc.gnosischain.com: no answer within 0.05 s"
    assert daemon == [True]


def test_a_chain_whose_check_crashes_fails_alone_and_redacted(monkeypatch):
    monkeypatch.setenv("FORK_RPC_BASE", "https://h.example/CRASHKEY12345")

    def crash(chain):
        if chain.name == "base":
            raise KeyError(f"no key for {chain.fork_url}")
        return D.Check(D.OK, chain.name)

    monkeypatch.setattr(D, "fork_check", crash)
    gnosis, base = D.fork_checks([FORK_CHAINS["gnosis"], FORK_CHAINS["base"]])
    assert gnosis == D.Check(D.OK, "gnosis") and base.status == D.FAIL
    assert base.what.startswith("base fork upstream h.example: KeyError") and "CRASHKEY" not in base.line()


class Recorder(http.server.BaseHTTPRequestHandler):
    """A local upstream that answers 302 to `to`; every request it gets is kept in `seen`."""

    to, seen = "", []

    def do_POST(self):  # the http.server API
        self.seen.append(dict(self.headers))
        self.send_response(302)
        self.send_header("Location", self.to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


def serve(**attrs):
    handler = type("Handler", (Recorder,), {"seen": [], **attrs})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, handler


def test_a_redirect_is_refused_and_the_other_host_never_gets_the_password(monkeypatch):
    other, got_there = serve()
    first, got_first = serve(to=f"http://localhost:{other.server_port}/steal")
    try:
        monkeypatch.setenv("FORK_RPC_BASE", f"http://alice:PASSWORD9876@127.0.0.1:{first.server_port}/rpc")
        got = D.fork_check(FORK_CHAINS["base"])
    finally:
        first.shutdown()
        other.shutdown()
    assert got.status == D.FAIL and "HTTP 302 redirect to localhost, not followed" in got.what
    assert "steal" not in got.line() and "PASSWORD9876" not in got.line()
    assert len(got_first.seen) == 1 and got_first.seen[0]["Authorization"].startswith("Basic ")
    assert got_there.seen == []  # the redirect's host never received the request or its header


def test_a_fork_upstream_that_serves_the_block_passes(monkeypatch):
    monkeypatch.delenv("FORK_RPC_GNOSIS", raising=False)
    monkeypatch.setattr(D, "balance_at", lambda url, address, block, label: None)
    got = D.fork_check(FORK_CHAINS["gnosis"])
    assert got == D.Check(D.OK, "gnosis fork upstream rpc.gnosischain.com (default) at block 49193000")


def test_a_failing_upstream_names_the_env_var_and_never_its_key(monkeypatch):
    monkeypatch.setenv("FORK_RPC_BASE", KEYED)

    def refuse(url, address, block, label):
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


def test_no_judges_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    got = D.judge_check(["codex:openrouter/x/y"], no_judges=True)
    assert got == D.Check(D.OK, "OPENROUTER_API_KEY not set (--no-judges: no judge or simulated user is called)")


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


def test_a_wallet_or_a_price_the_run_refuses_fails_the_arm(monkeypatch):
    monkeypatch.setattr(A, "harness_problem", pytest.fail)  # refused before the harness is looked at
    monkeypatch.setattr(pricing, "register_price", lambda model: model == "openrouter/known/model")
    wallet, typo, none = D.arm_checks(["hermes:openrouter/known/model|wallet=nope", "codex:openrouter/typo/m", "codex"])
    assert wallet.status == D.FAIL and "unknown wallet 'nope'" in wallet.what
    assert typo.what == "arm codex:openrouter/typo/m: no price known for 'openrouter/typo/m'"
    assert none.what == "arm codex: no model given" and "<kind>:<model>" in none.fix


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
    asked = []
    monkeypatch.setattr(isolation, "problems", lambda workers: asked.append(workers) or [])
    assert D.isolation_check(4) == D.Check(D.OK, "agent isolation: available for 4 worker(s)")
    assert D.isolation_check().status == D.OK and asked == [4, 2]  # the run's --workers, 2 by default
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
    monkeypatch.setattr(D, "anvil_check", lambda: D.Check(D.WARN, "anvil", "foundryup"))
    monkeypatch.setattr(D, "fork_checks", lambda: [D.Check(D.FAIL if failing else D.OK, "gnosis", "set it")])
    monkeypatch.setattr(D, "judge_check", lambda arms, no_judges: D.Check(D.OK, f"key no_judges={no_judges}"))
    monkeypatch.setattr(D, "arm_checks", lambda arms: [D.Check(D.OK, f"arm {a}") for a in arms])
    monkeypatch.setattr(D, "heldout_check", lambda: D.Check(D.INFO, "held-out"))
    monkeypatch.setattr(D, "isolation_check", lambda workers: D.Check(D.SKIP, f"isolation {workers}"))


def test_checks_run_in_order_and_warnings_dont_fail(monkeypatch, capsys):
    fake_all(monkeypatch)
    assert [c.what for c in D.checks(["oracle"], workers=3, no_judges=True)] == [
        "python",
        "anvil",
        "gnosis",
        "key no_judges=True",
        "arm oracle",
        "held-out",
        "isolation 3",
    ]
    assert D.main(["oracle"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "ready: every check the selected arms need passed"


def test_a_failure_exits_one(monkeypatch, capsys):
    fake_all(monkeypatch, failing=True)
    assert D.main(["oracle"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert "FAIL  gnosis -> set it" in out and out[-1] == "1 check(s) failed"


def test_a_check_that_crashes_is_a_fail_line_and_the_rest_still_print(monkeypatch, capsys):
    fake_all(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-crash-secret-value")

    def crash():
        print("anvil started", flush=True)  # what the doctor printed before the crash stays printed
        raise KeyError("sk-or-v1-crash-secret-value")

    monkeypatch.setattr(D, "anvil_check", crash)
    assert D.main(["oracle"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == ["ok    python", "anvil started"]
    assert out[2].startswith("FAIL  anvil: the check itself failed: KeyError") and "crash-secret" not in out[2]
    assert "ok    gnosis -> set it" in out and out[-1] == "1 check(s) failed"


def test_run_doctor_parses_the_flag_and_runs_no_trial(monkeypatch):
    seen = []
    monkeypatch.setattr(D, "main", lambda *a: seen.append(a) or 7)
    monkeypatch.setattr(R, "pick", lambda a: pytest.fail("the doctor selected tasks"))
    assert R.main(["--doctor"]) == 7
    argv = ["--doctor", "--arms", "oracle,codex:m", "--workers", "4", "--no-judges"]
    assert R.main(argv) == 7
    assert seen == [(["oracle", "null", "cheater"], 2, False), (["oracle", "codex:m"], 4, True)]

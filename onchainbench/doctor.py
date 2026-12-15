"""`python -m onchainbench.run --doctor [--arms <list>]`: is this machine set up to run the bench? One line per check,
with its status and, when it fails, the fix. No trial runs and no model is called.

Each check reuses the run's own preflight where there is one (`run.harness_preflight`, `run.harness_versions`,
`run.python_packages`, `wallets.check_arm`, `pricing.register_price`, `evm.anvil_version`, `isolation.problems`,
`tasks.heldout_dir`), so the doctor and the run agree on what refuses a run. A FAIL is something the selected arms
need; WARN and info lines never change the exit code. Each line is printed as its check finishes, and a check that
fails unexpectedly becomes a FAIL line of its own.
"""

from __future__ import annotations

import http.client
import json
import os
import platform
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass

from onchainbench import arms as A
from onchainbench import connect_impl, redact

OK, WARN, FAIL, SKIP, INFO = "ok", "WARN", "FAIL", "skip", "info"
MIN_PYTHON = (3, 11)  # pyproject.toml's requires-python
ANVIL_PIN = "v1.9.0"  # the Foundry build CI installs (.github/workflows/check.yml)
ANVIL_SECONDS = 15
RPC_SECONDS = 8  # per socket operation (connect, send, each read); the chains are checked in parallel
FORK_SECONDS = 20  # the whole fork-upstream check, wall clock
ERROR_CHARS = 300  # an error's length in its line, cut after redaction
UA = {"User-Agent": "onchainbench-doctor"}
FOUNDRY_FIX = f"install Foundry: curl -L https://foundry.paradigm.xyz | bash && foundryup --install {ANVIL_PIN}"
INSTALL_FIX = 'VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[dev]" (README, Setup)'


@dataclass(frozen=True)
class Check:
    status: str
    what: str
    fix: str = ""

    def line(self) -> str:
        return f"{self.status:<5} {self.what}" + (f" -> {self.fix}" if self.fix else "")


def python_checks() -> list[Check]:
    """Python's version, whether it runs in a virtual environment, and the bench's dependencies installed. The
    dependencies row can report litellm, pyyaml and zstandard; without eth-abi, eth-account, eth-hash or eth-utils
    the bench can't import at all (onchainbench.evm needs them), so `python -m onchainbench.run` stops with a
    ModuleNotFoundError naming the package before the doctor starts."""
    from onchainbench.run import python_packages

    have = sys.version_info[:2]
    out = [
        Check(OK, f"python {platform.python_version()}")
        if have >= MIN_PYTHON
        else Check(
            FAIL,
            f"python {platform.python_version()} (needs {'.'.join(map(str, MIN_PYTHON))} or later)",
            "uv venv .venv -p 3.12, then " + INSTALL_FIX,
        )
    ]
    if sys.prefix != sys.base_prefix:
        out.append(Check(OK, f"venv {sys.prefix}"))
    else:
        out.append(Check(WARN, "not in a virtual environment", "uv venv .venv -p 3.12, then " + INSTALL_FIX))
    missing = sorted(name for name, v in python_packages().items() if v is None)
    if missing:
        out.append(Check(FAIL, f"dependencies missing: {', '.join(missing)}", INSTALL_FIX))
    else:
        out.append(Check(OK, "dependencies installed"))
    return out


def extras_check(impl: str) -> Check:
    """The optional extras the run needs: no arm needs one; `--connect-impl connect` needs the `connect` extra."""
    if impl == connect_impl.BENCH:
        return Check(OK, "extras: none needed (the `connect` extra only for --connect-impl connect)")
    if why := connect_impl.refusal(impl):
        return Check(FAIL, f"extras: --connect-impl {impl}: {why}", INSTALL_FIX.replace("[dev]", "[dev,connect]"))
    return Check(OK, f"extras: connect installed (--connect-impl {impl})")


def anvil_check() -> Check:
    """Anvil installed, and its build against the one CI pins: a different build runs, but its trials never combine
    with the pinned build's (run.provenance_conflicts)."""
    from onchainbench.evm import anvil_bin, anvil_version

    if not os.path.exists(anvil_bin()):
        return Check(FAIL, "anvil not found", FOUNDRY_FIX)
    version = anvil_version(ANVIL_SECONDS)
    if version is None:
        return Check(FAIL, f"anvil at {anvil_bin()} did not start", FOUNDRY_FIX)
    if ANVIL_PIN in version:
        return Check(OK, f"anvil {version} (pinned {ANVIL_PIN})")
    return Check(WARN, f"anvil {version} (pinned {ANVIL_PIN})", f"foundryup --install {ANVIL_PIN}")


def host(url: str, label: str = "URL") -> str:
    """Only a URL's host (redact.upstream): never its userinfo, path or query, which may carry a key or a password;
    `<unparseable LABEL>` for a URL that can't be cut safely."""
    return redact.upstream(url, label).host


def env_name(chain) -> str:
    return f"FORK_RPC_{chain.name.upper()}"


def _request(url: str, label: str = "URL") -> tuple[str, dict]:
    """(the URL without its userinfo, the request's headers): a user name or password goes in a Basic auth header,
    as the run's relay in front of Anvil sends it (redact.upstream, shared with evm.UpstreamRelay)."""
    cut = redact.upstream(url, label)
    if cut.request_url is None:
        raise RuntimeError(f"{cut.host}: {redact.UNPARSEABLE_FIX}")
    # a User-Agent of its own: some public RPCs refuse urllib's default one with a 403, which Anvil never sees
    return cut.request_url, {"Content-Type": "application/json", **UA, **cut.auth}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Redirects are refused, as the run's relay refuses them: following one would hand the Authorization header
    (an upstream's password) to whatever host the redirect names. The error names the status and that host only."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"HTTP {code} redirect to {host(newurl)}, not followed: use the URL it redirects to")


# no proxy, as the run's relay (http.client) uses none: through http(s)_proxy an upstream the relay can't reach
# would pass here
def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)


_OPENER = _opener()


def _open(req: urllib.request.Request, timeout: float):
    return _OPENER.open(req, timeout=timeout)


def balance_at(url: str, address: str, block: int, timeout: float = RPC_SECONDS, label: str = "URL") -> None:
    """One eth_getBalance at the block: raises unless the upstream serves state there (an archive node does; most
    public full nodes refuse a block that old). `timeout` bounds each socket operation, not the whole call."""
    call = {"jsonrpc": "2.0", "id": 1, "method": "eth_getBalance", "params": [address, hex(block)]}
    clean, headers = _request(url, label)
    req = urllib.request.Request(clean, json.dumps(call).encode(), headers)
    with _open(req, timeout) as r:
        out = json.loads(r.read())
    if not isinstance(out, dict):
        raise RuntimeError(f"not a JSON-RPC answer: a JSON {type(out).__name__}")
    if "result" in out:
        return
    err = out.get("error")
    raise RuntimeError(str((err.get("message") if isinstance(err, dict) else err) or out))


def fork_fix(chain) -> str:
    env = env_name(chain)
    return f"set {env} to an archive RPC for {chain.name} (in .env; a paid archive node is the robust option)"


def fork_error(e: BaseException, chain) -> str:
    """An error about a chain's upstream, redacted (redact.upstream_text: every part of the userinfo, path and query)
    before it is shortened, so a key cut in two is never half printed."""
    return redact.upstream_text(f"{type(e).__name__}: {e}", chain.fork_url, env_name(chain))[:ERROR_CHARS]


def fork_check(chain) -> Check:
    """Whether a chain's fork upstream (FORK_RPC_<CHAIN>, else forks.py's default) serves state at its pinned block."""
    env, url = env_name(chain), chain.fork_url
    if not url:
        return Check(FAIL, f"{chain.name} fork upstream: none configured", fork_fix(chain))
    source = env if os.environ.get(env) else "default"
    cut = redact.upstream(url, env)
    if cut.request_url is None:  # no part of it is shown: it may be a password's
        what = f"{chain.name} fork upstream {cut.host} can't be read safely"
        return Check(FAIL, what, f"{redact.UNPARSEABLE_FIX} in {env}")
    what = f"{chain.name} fork upstream {cut.host} ({source}) at block {chain.block}"
    try:
        balance_at(url, chain.wrapped.address, chain.block, label=env)
    # URLError and timeouts (OSError), an unreadable answer (ValueError), a truncated answer or a URL urllib refuses
    # (HTTPException: IncompleteRead, InvalidURL), an error answer (RuntimeError)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as e:
        return Check(FAIL, f"{what}: {fork_error(e, chain)}", fork_fix(chain))
    return Check(OK, what)


def fork_checks(chains: list | None = None, deadline: float = FORK_SECONDS) -> list[Check]:
    """Every chain's upstream, checked in parallel, listed in forks.py's order; a chain still unanswered after
    `deadline` seconds in all (the per-socket timeout doesn't bound a trickling answer) fails."""
    from onchainbench.forks import FORK_CHAINS

    chains = list(FORK_CHAINS.values()) if chains is None else chains
    box: dict[int, Check] = {}

    def work(i: int, chain) -> None:
        try:
            box[i] = fork_check(chain)
        except Exception as e:  # noqa: BLE001 - reported as the chain's FAIL line
            shown = host(chain.fork_url, env_name(chain))
            box[i] = Check(FAIL, f"{chain.name} fork upstream {shown}: {fork_error(e, chain)}", fork_fix(chain))

    # daemon threads, not an executor joined at exit: an upstream still trickling bytes can't hold the process
    threads = [
        threading.Thread(target=work, args=(i, c), daemon=True, name=f"onchainbench-doctor-{c.name}")
        for i, c in enumerate(chains)
    ]
    for th in threads:
        th.start()
    end = time.monotonic() + deadline
    for th in threads:
        th.join(max(0.0, end - time.monotonic()))
    late = "fork upstream {}: no answer within {:g} s"
    return [
        box.get(i) or Check(FAIL, f"{c.name} " + late.format(host(c.fork_url, env_name(c)), deadline), fork_fix(c))
        for i, c in enumerate(chains)
    ]


def judge_check(arms: list[str], no_judges: bool = False) -> Check:
    """The OpenRouter key the judges and simulated users need (model arms, unless --no-judges). The run's judge
    preflight makes a paid call, so the doctor only checks that the key is set; the key itself is never printed."""
    from onchainbench.run import NO_JUDGES_HINT, helper_models

    have = bool(os.environ.get("OPENROUTER_API_KEY"))
    state = "set" if have else "not set"
    if not helper_models(arms):
        return Check(OK, f"OPENROUTER_API_KEY {state} (scripted arms only: no judge or simulated user is called)")
    if no_judges:
        return Check(OK, f"OPENROUTER_API_KEY {state} (--no-judges: no judge or simulated user is called)")
    if not have:
        return Check(FAIL, "OPENROUTER_API_KEY not set (the judges and simulated users call OpenRouter)",
                     f"set OPENROUTER_API_KEY in .env, {NO_JUDGES_HINT}")  # fmt: skip
    return Check(OK, "OPENROUTER_API_KEY set (the judge preflight call is paid, so it is left to the run)")


def arm_checks(arms: list[str]) -> list[Check]:
    """Each arm resolves as the run checks it: a kind the bench runs, its wallet adapter (wallets.check_arm), a price
    for its model (pricing.register_price), its harness installed and its version readable (the run's
    harness_preflight and harness_versions, with their install hints)."""
    from onchainbench import wallets
    from onchainbench.pricing import register_price
    from onchainbench.run import OPENROUTER_CLI_KINDS, harness_preflight, harness_versions, install_hints

    out = []
    for arm in arms:
        kind, model, mods = A.parse_arm(arm)
        if not A.known_kind(kind):
            out.append(Check(FAIL, f"arm {arm}: unknown kind {kind!r}", "use a kind arms.py runs (CONTRIBUTING.md)"))
            continue
        hint = install_hints([arm]).strip().removeprefix(f"{arm}: ")
        if why := wallets.check_arm(kind, mods):
            out.append(Check(FAIL, f"arm {arm}: {why}", hint or "see CONTRIBUTING.md, wallet adapters"))
            continue
        if (A.priced(kind) or kind in OPENROUTER_CLI_KINDS) and not register_price(model):
            what = f"arm {arm}: no price known for {model!r}" if model else f"arm {arm}: no model given"
            out.append(Check(FAIL, what, "name a model the bench prices, as <kind>:<model> (README)"))
            continue
        if problems := harness_preflight([arm]):
            out.append(Check(FAIL, f"arm {problems[0]}", hint or "see CONTRIBUTING.md"))
            continue
        if kind.startswith("hermes") and (why := A.hermes_mcp_problem()):
            out.append(Check(FAIL, f"arm {arm}: {why}", hint or "see README.md"))
            continue
        versions, problems = harness_versions([arm])
        if problems:
            out.append(Check(FAIL, f"arm {problems[0]}", hint or "see CONTRIBUTING.md"))
        else:
            out.append(Check(OK, f"arm {arm}: {versions[arm]}"))
    return out


def heldout_check() -> Check:
    """Whether this checkout has the held-out set (only present or absent)."""
    from onchainbench.tasks import HELDOUT_ENV, heldout_dir

    if heldout_dir() is not None:
        return Check(INFO, "held-out set: present")
    return Check(INFO, f"held-out set: absent (the open track runs without it; {HELDOUT_ENV} points at one)")


def isolation_check(workers: int = 2) -> Check:
    """Whether agent isolation can run here for the run's --workers (isolation.problems, the run's own preflight;
    Linux only). A FAIL only when it is requested (ONCHAINBENCH_AGENT_ISOLATION) and can't run."""
    from onchainbench import isolation

    if platform.system() != "Linux":
        return Check(SKIP, f"agent isolation: Linux only (runs here are unisolated; {isolation.FLAG} needs Linux)")
    try:
        problems = isolation.problems(workers)
    except Exception as e:  # noqa: BLE001 - reported as a problem
        problems = [f"{type(e).__name__}: {e}"]
    if not problems:
        return Check(OK, f"agent isolation: available for {workers} worker(s)")
    status = FAIL if isolation.requested() else WARN
    return Check(status, "agent isolation: " + "; ".join(problems), "see README, Agent isolation")


def scrubbed(msg: str) -> str:
    """What an unexpected error may print: every fork upstream's userinfo, path and query redacted
    (redact.upstream_text), and the OpenRouter key."""
    from onchainbench.forks import FORK_CHAINS

    for c in FORK_CHAINS.values():
        if c.fork_url:
            msg = redact.upstream_text(msg, c.fork_url, env_name(c))
    return redact.text(msg, [os.environ.get("OPENROUTER_API_KEY") or ""])


def guarded(name: str, check) -> list[Check]:
    """A check's lines; an error it didn't expect becomes one FAIL line (redacted), so the checks after it still run
    and the lines before it are already printed."""
    try:
        got = check()
    except Exception as e:  # noqa: BLE001 - reported as the check's FAIL line
        why = scrubbed(f"{type(e).__name__}: {e}")[:ERROR_CHARS]
        return [Check(FAIL, f"{name}: the check itself failed: {why}", "please report it (with this line)")]
    return got if isinstance(got, list) else [got]


def checks(
    arms: list[str], impl: str = connect_impl.BENCH, workers: int = 2, no_judges: bool = False
) -> Iterator[Check]:
    """Every check, in the order a newcomer fixes them, each yielded as soon as it is done."""
    steps = [
        ("python", python_checks),
        ("extras", lambda: extras_check(impl)),
        ("anvil", anvil_check),
        ("fork upstreams", fork_checks),
        ("OPENROUTER_API_KEY", lambda: judge_check(arms, no_judges)),
        ("arms", lambda: arm_checks(arms)),
        ("held-out set", heldout_check),
        ("agent isolation", lambda: isolation_check(workers)),
    ]
    for name, check in steps:
        yield from guarded(name, check)


def main(arms: list[str], impl: str = connect_impl.BENCH, workers: int = 2, no_judges: bool = False) -> int:
    """Print each check's line as it finishes; 0 when nothing the selected arms need failed, else 1."""
    failed = 0
    for c in checks(arms, impl, workers, no_judges):
        print(c.line(), flush=True)
        failed += c.status == FAIL
    print(f"{failed} check(s) failed" if failed else "ready: every check the selected arms need passed")
    return 1 if failed else 0

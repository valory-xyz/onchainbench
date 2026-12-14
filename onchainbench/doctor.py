"""`python -m onchainbench.run --doctor [--arms <list>]`: is this machine set up to run the bench? One line per check,
with its status and, when it fails, the fix. No trial runs and no model is called.

Each check reuses the run's own preflight where there is one (`run.harness_preflight`, `run.harness_versions`,
`run.python_packages`, `evm.anvil_version`, `isolation.problems`, `tasks.heldout_dir`), so the doctor and the run
agree on what refuses a run. A FAIL is something the selected arms need; WARN and info lines never change the exit
code.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import platform
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from onchainbench import arms as A
from onchainbench import connect_impl

OK, WARN, FAIL, SKIP, INFO = "ok", "WARN", "FAIL", "skip", "info"
MIN_PYTHON = (3, 11)  # pyproject.toml's requires-python
ANVIL_PIN = "v1.9.0"  # the Foundry build CI installs (.github/workflows/check.yml)
ANVIL_SECONDS = 15
RPC_SECONDS = 8  # per chain; the chains are checked in parallel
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
    """Python's version, whether it runs in a virtual environment, and the bench's dependencies installed."""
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


def host(url: str) -> str:
    """Only a URL's host: its path and query may carry an API key."""
    return urllib.parse.urlsplit(url).hostname or "?"


def _redacted(msg: str, url: str) -> str:
    """An error message with the URL replaced by its host, and its path and query (where a key may sit) redacted."""
    parts = urllib.parse.urlsplit(url)
    msg = msg.replace(url, host(url))
    for secret in (parts.path.strip("/"), parts.query):
        if secret:
            msg = msg.replace(secret, "[redacted]")
    return msg


def balance_at(url: str, address: str, block: int, timeout: float = RPC_SECONDS) -> None:
    """One eth_getBalance at the block: raises unless the upstream serves state there (an archive node does; most
    public full nodes refuse a block that old)."""
    call = {"jsonrpc": "2.0", "id": 1, "method": "eth_getBalance", "params": [address, hex(block)]}
    # a User-Agent of its own: some public RPCs refuse urllib's default one with a 403, which Anvil never sees
    req = urllib.request.Request(url, json.dumps(call).encode(), {"Content-Type": "application/json", **UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if "result" not in out:
        raise RuntimeError(str((out.get("error") or {}).get("message") or out)[:200])


def fork_check(chain) -> Check:
    """Whether a chain's fork upstream (FORK_RPC_<CHAIN>, else forks.py's default) serves state at its pinned block."""
    env = f"FORK_RPC_{chain.name.upper()}"
    fix = f"set {env} to an archive RPC for {chain.name} (in .env; a paid archive node is the robust option)"
    url = chain.fork_url
    if not url:
        return Check(FAIL, f"{chain.name} fork upstream: none configured", fix)
    source = env if os.environ.get(env) else "default"
    what = f"{chain.name} fork upstream {host(url)} ({source}) at block {chain.block}"
    try:
        balance_at(url, chain.wrapped.address, chain.block)
    except (OSError, ValueError, RuntimeError) as e:  # URLError, a timeout, an unreadable or error answer
        return Check(FAIL, f"{what}: {_redacted(f'{type(e).__name__}: {e}', url)}", fix)
    return Check(OK, what)


def fork_checks(chains: list | None = None) -> list[Check]:
    """Every chain's upstream, checked in parallel, listed in forks.py's order."""
    from onchainbench.forks import FORK_CHAINS

    chains = list(FORK_CHAINS.values()) if chains is None else chains
    with cf.ThreadPoolExecutor(max_workers=max(1, len(chains))) as ex:
        return list(ex.map(fork_check, chains))


def judge_check(arms: list[str]) -> Check:
    """The OpenRouter key the judges and simulated users need (model arms only). The run's judge preflight makes a
    paid call, so the doctor only checks that the key is set; the key itself is never printed."""
    from onchainbench.run import NO_JUDGES_HINT, helper_models

    have = bool(os.environ.get("OPENROUTER_API_KEY"))
    if not helper_models(arms):
        state = "set" if have else "not set"
        return Check(OK, f"OPENROUTER_API_KEY {state} (scripted arms only: no judge or simulated user is called)")
    if not have:
        return Check(FAIL, "OPENROUTER_API_KEY not set (the judges and simulated users call OpenRouter)",
                     f"set OPENROUTER_API_KEY in .env, {NO_JUDGES_HINT}")  # fmt: skip
    return Check(OK, "OPENROUTER_API_KEY set (the judge preflight call is paid, so it is left to the run)")


def arm_checks(arms: list[str]) -> list[Check]:
    """Each arm resolves: a kind the bench runs, its harness installed and its version readable (the run's
    harness_preflight and harness_versions, with their install hints)."""
    from onchainbench.run import harness_preflight, harness_versions, install_hints

    out = []
    for arm in arms:
        kind = A.parse_arm(arm)[0]
        if not A.known_kind(kind):
            out.append(Check(FAIL, f"arm {arm}: unknown kind {kind!r}", "use a kind arms.py runs (CONTRIBUTING.md)"))
            continue
        hint = install_hints([arm]).strip().removeprefix(f"{arm}: ")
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


def isolation_check() -> Check:
    """Whether agent isolation can run here (isolation.problems, the run's own preflight; Linux only). A FAIL only
    when it is requested (ONCHAINBENCH_AGENT_ISOLATION) and can't run."""
    from onchainbench import isolation

    if platform.system() != "Linux":
        return Check(SKIP, f"agent isolation: Linux only (runs here are unisolated; {isolation.FLAG} needs Linux)")
    try:
        problems = isolation.problems(1)
    except Exception as e:  # noqa: BLE001 - reported as a problem
        problems = [f"{type(e).__name__}: {e}"]
    if not problems:
        return Check(OK, "agent isolation: available")
    status = FAIL if isolation.requested() else WARN
    return Check(status, "agent isolation: " + "; ".join(problems), "see README, Agent isolation")


def checks(arms: list[str], impl: str = connect_impl.BENCH) -> list[Check]:
    """Every check, in the order a newcomer fixes them."""
    return [
        *python_checks(),
        extras_check(impl),
        anvil_check(),
        *fork_checks(),
        judge_check(arms),
        *arm_checks(arms),
        heldout_check(),
        isolation_check(),
    ]


def main(arms: list[str], impl: str = connect_impl.BENCH) -> int:
    """Print every check's line; 0 when nothing the selected arms need failed, else 1."""
    results = checks(arms, impl)
    for c in results:
        print(c.line(), flush=True)
    failed = sum(c.status == FAIL for c in results)
    print(f"{failed} check(s) failed" if failed else "ready: every check the selected arms need passed")
    return 1 if failed else 0

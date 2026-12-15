"""Secrets out of what a run keeps: transcripts, session files and trial records, the same for every arm.

An agent may read its own `.mcp.json` (it is the agent's config), so Connect's bearer token can end up in a tool's
output, and from there in a saved transcript. What the agent sees during the trial is never changed: only the saved
copies are redacted, when the runner writes them (run.keep_transcript, isolation.hand_over_sessions, the trial's
record). Three things are replaced with `[redacted]`:
- the trial's own secrets, matched by value (metrics.secrets: Connect's token, the signing key, the brokers' tokens,
  the model and provisioning keys an arm registered), with the encodings the leak check looks for;
- `Bearer <token>` wherever it appears, with or without `Authorization:`;
- common key shapes (`KEY_SHAPES`): `sk-...` (OpenAI, OpenRouter's `sk-or-...`, Anthropic's `sk-ant-...`), GitHub's
  `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_` and `github_pat_`, AWS's `AKIA`/`ASIA` key ids, Slack's `xox[abpr]-`, and PEM
  private key blocks. The same rule for every arm (OpenClaw's own redaction is off in its exports).
Nothing is redacted for its name alone: `TOKEN=<value>`, `api_key: <value>` or `secret=<value>` keeps the value
unless it is one of the trial's secrets or has a key's shape, so an ordinary value (a contract address in a shell
variable named `TOKEN`) stays readable. A harness may redact by name itself before the runner sees its output:
Codex's `exec --json` shows such a value in a command line as `[REDACTED_SECRET]`.

A run recorded before this has no secrets to match by value: `python -m onchainbench.redact <results dir>` rewrites
its files with the patterns, and first collects every bearer token the files show (Connect's token is
`secrets.token_urlsafe(16)`, a brokers' `token_urlsafe(24)`), so a copy of one printed without `Bearer` goes too.
A key with no known shape printed without `Bearer` is found only by value: `--secrets-file` gives the run's keys.
Files that aren't UTF-8 text (a session database) are masked to the same length instead, so they stay readable.
"""

from __future__ import annotations

import argparse
import base64
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

REDACTED = "[redacted]"
SECRET_MIN = 8  # a value this short isn't a credential, and matching it would redact ordinary text
TOKEN = r"[A-Za-z0-9._~+/-]{16,}=*"  # a bearer token: Connect's and the brokers' are urlsafe base64 (22, 32 chars)
# after "Bearer", anything token-shaped but an EVM address (public data, never a credential); the address must end
# the token: `\b` would also let `0x<address>.xyz` or `0x<address>-xyz` through
BEARER = re.compile(rf"(\bBearer\s+)(?!0x[0-9a-f]{{40}}(?![A-Za-z0-9._~+/=-]))({TOKEN})", re.I)
KEY_SHAPES = re.compile(
    "|".join(
        (
            r"\bsk-[A-Za-z0-9_-]{16,}",  # OpenAI, OpenRouter's sk-or-..., Anthropic's sk-ant-...
            r"\bgh[pousr]_[A-Za-z0-9]{36,}",  # GitHub tokens: personal, OAuth, user-to-server, server, refresh
            r"\bgithub_pat_[A-Za-z0-9_]{22,}",  # GitHub fine-grained personal access tokens
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",  # AWS access key ids (long-term, temporary)
            r"\bxox[abpr]-[A-Za-z0-9-]{10,}",  # Slack tokens
            # a PEM private key block, to its END line; one cut short (truncated output) through its base64 lines
            r"(?s:-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----|(?:(?:\s|\\n|\\r)*[A-Za-z0-9+/=]{16,})*))",
        )
    )
)


def forms(secret: str) -> set[str]:
    """A secret as written, without 0x, and base64- or hex-encoded (the copies metrics.token_leaks counts); a hex
    secret (a private key) also as the base64 of its raw bytes."""
    raw, b = secret.removeprefix("0x"), secret.encode()
    out = {secret, raw, base64.b64encode(b).decode(), base64.urlsafe_b64encode(b).decode().rstrip("="), b.hex()}
    try:
        key = bytes.fromhex(raw)
    except ValueError:  # not hex, or an odd number of digits
        key = b""
    if key:
        out |= {base64.b64encode(key).decode(), base64.urlsafe_b64encode(key).decode().rstrip("=")}
    return {f for f in out if len(f) >= SECRET_MIN}


@dataclass(frozen=True)
class Upstream:
    """An upstream RPC URL (FORK_RPC_<CHAIN>), cut once for everything that shows it, sends to it or redacts it.

    - `host`: what a message may show: the hostname, never the userinfo, path or query; `<unparseable LABEL>` when
      the URL can't be cut safely (a reserved character such as `/ ? # @` left unencoded in the user name or
      password moves part of it into what would be the host, the port or the path).
    - `request_url`: the URL without its userinfo (None when unparseable); `auth`: its Basic Authorization header,
      sent whenever a user name or a password is given.
    - `secrets`: every part of the userinfo, path and query, as written and decoded, the userinfo's base64 (the
      header's value), with no minimum length: all of it is redacted from a message about this URL.
    - `parts`: the decoded user name, password, path segments and query values (arms.url_credentials picks the ones
      long enough to be a credential); `password`: the decoded password ("" without one).
    """

    host: str
    request_url: str | None
    auth: dict = field(default_factory=dict)
    secrets: tuple[str, ...] = ()
    parts: tuple[str, ...] = ()
    password: str = ""


_PIECES = re.compile(r"[/:@?#&=;\s]+")
_AFTER_HOST = re.compile(r"[/?&=#\s]+")
UNPARSEABLE_FIX = "percent-encode reserved characters (/ ? # @ :) in its user name and password"


def upstream(url: str, label: str = "fork RPC URL") -> Upstream:
    """`url` cut into what may be shown, sent and redacted (`Upstream`)."""
    from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

    rest = url.partition("://")[2] or url
    try:
        u = urlsplit(url)
        u.port  # noqa: B018 - raises for a port that isn't a number: part of a password cut at a reserved character
    except ValueError:
        u = None
    if u is None or u.scheme not in ("http", "https") or not u.hostname or "@" in u.path + u.query + u.fragment:
        pieces = [rest, *_PIECES.split(rest)]
        return Upstream(f"<unparseable {label}>", None, secrets=_forms_of(pieces))
    userinfo, at, hostport = u.netloc.rpartition("@")
    raw_user, _, raw_password = userinfo.partition(":")
    user, password = unquote(raw_user), unquote(raw_password)
    values = [v for _, v in parse_qsl(u.query, keep_blank_values=True)]
    segments = [unquote(s) for s in u.path.split("/")]
    auth, basic = {}, ""
    if user or password:
        basic = base64.b64encode(f"{user}:{password}".encode()).decode()
        auth = {"Authorization": f"Basic {basic}"}
    pieces = [userinfo, raw_user, raw_password, user, password, basic, u.path.strip("/"), u.query]
    pieces += [*u.path.split("/"), *segments, *values]
    # and from the URL as written: urlsplit drops tabs and line breaks (a pasted env line), which an error quoting the
    # raw path (http.client's InvalidURL) keeps
    after_host = rest.partition("/")[2]
    pieces += [after_host, *_AFTER_HOST.split(after_host)]
    return Upstream(
        u.hostname,
        urlunsplit(u._replace(netloc=hostport)) if at else url,
        auth,
        _forms_of(pieces),
        tuple(dict.fromkeys(x for x in [user, password, *segments, *values] if x)),
        password,
    )


def _forms_of(pieces: list[str]) -> tuple[str, ...]:
    from urllib.parse import unquote

    return tuple(sorted({x for p in pieces if p for x in (p, unquote(p))}, key=len, reverse=True))


def upstream_text(s: str, url: str, label: str = "fork RPC URL") -> str:
    """A message about `url` with the URL shown as its host and every part of its userinfo, path and query redacted,
    however short (one pass, longest first, so no fragment of a longer secret is left), then `text`'s patterns."""
    up = upstream(url, label)
    s = s.replace(url, "\0")
    if up.secrets:
        s = re.sub("|".join(map(re.escape, up.secrets)), REDACTED, s, flags=re.I)
    return text(s.replace("\0", up.host))


def text(s: str, secrets: Iterable[str] = ()) -> str:
    values = {f for v in secrets if v and len(v) >= SECRET_MIN for f in forms(v)}
    for v in sorted(values, key=len, reverse=True):  # longest first: a form inside another goes with it
        s = re.sub(re.escape(v), REDACTED, s, flags=re.I)
    s = BEARER.sub(lambda m: m.group(1) + REDACTED, s)
    return KEY_SHAPES.sub(REDACTED, s)


def data(obj, secrets: Iterable[str] = ()):
    """A copy of a JSON-shaped value with every string redacted (keys too); the original is left as it was."""
    secrets = list(secrets)
    if isinstance(obj, str):
        return text(obj, secrets)
    if isinstance(obj, dict):
        return {data(k, secrets) if isinstance(k, str) else k: data(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [data(v, secrets) for v in obj]
    if isinstance(obj, tuple):
        return tuple(data(v, secrets) for v in obj)
    return obj


def masked(s: str, secrets: Iterable[str] = ()) -> str:
    """`text`'s redaction with each match overwritten by as many `*` as it has characters: for a binary file (a
    session database), where a shorter replacement would move every offset after it and corrupt the file."""
    values = {f for v in secrets if v and len(v) >= SECRET_MIN for f in forms(v)}
    for v in sorted(values, key=len, reverse=True):
        s = re.sub(re.escape(v), lambda m: "*" * len(m.group(0)), s, flags=re.I)
    s = BEARER.sub(lambda m: m.group(1) + "*" * len(m.group(2)), s)
    return KEY_SHAPES.sub(lambda m: "*" * len(m.group(0)), s)


def _read(path: Path) -> tuple[str, bool] | None:
    """A file's text and whether it is UTF-8; a binary file is read byte for byte (latin-1), None if unreadable."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("latin-1"), False


def file(path: Path, secrets: Iterable[str] = ()) -> bool:
    """Redact a file in place; True if it changed. Text is redacted with `[redacted]`; a file that isn't UTF-8 text
    is masked to the same length, byte for byte (`masked`), so its structure is kept."""
    if (got := _read(path)) is None:
        return False
    old, is_text = got
    new = text(old, secrets) if is_text else masked(old, secrets)
    if new != old:
        path.write_bytes(new.encode("utf-8" if is_text else "latin-1"))
    return new != old


def tree(path: Path, secrets: Iterable[str] = ()) -> list[Path]:
    """A file, or every file under a directory; the ones that changed."""
    secrets = list(secrets)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path] if path.is_file() else []
    return [p for p in files if file(p, secrets)]


def trial_secrets(t) -> list[str]:
    """Every secret of a trial (metrics.secrets), or none when it failed before it had any."""
    if not hasattr(getattr(t, "fc", None), "token"):
        d = getattr(t, "data", None) or {}
        return [*d.get("secrets", []), *d.get("named_secrets", {}).values()]
    from onchainbench.metrics import secrets

    return list(secrets(t).values())


def bearer_tokens(s: str) -> set[str]:
    return {m.group(2) for m in BEARER.finditer(s)}


def run(root: Path, known: Iterable[str] = ()) -> list[Path]:
    """An existing results dir (a run, or a folder of runs): every bearer token any of its files shows is collected
    first, then every file is redacted with those tokens, the `known` secrets (the run's keys, where the person
    redacting has them: a key with no known shape printed without "Bearer" is found only by value) and the patterns.
    Returns the files that changed."""
    files = sorted(p for p in root.rglob("*") if p.is_file())
    found = set(known)
    for p in files:
        if (got := _read(p)) is not None:
            found |= bearer_tokens(got[0])
    return [p for p in files if file(p, found)]


def secrets_file(path: Path) -> list[str]:
    """One secret per line (blank lines and `#` comments skipped): a file, so no key goes on a command line."""
    lines = (s.strip() for s in path.read_text(encoding="utf-8").splitlines())
    return [s for s in lines if s and not s.startswith("#")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m onchainbench.redact", description="Redact secrets from a run's saved files, in place."
    )
    ap.add_argument("dirs", nargs="+", type=Path, help="a results dir (results/<run>) or a folder of them")
    ap.add_argument(
        "--secrets-file",
        type=Path,
        help="the run's keys, one per line, redacted by value too (for a key with no known shape)",
    )
    a = ap.parse_args(argv)
    for d in a.dirs:
        if not d.is_dir():
            print(f"{d}: not a directory")
            return 2
    known = secrets_file(a.secrets_file) if a.secrets_file else []
    for d in a.dirs:
        changed = run(d, known)
        print(f"{d}: redacted {len(changed)} file(s)")
        for p in changed:
            print(f"  {p.relative_to(d)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

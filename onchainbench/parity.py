"""Compare two runs of the same tasks and the same seed, and print where their behaviour differs.

    python -m onchainbench.parity <run_a> <run_b>

The two runs are whichever the caller wants held against each other: the same build twice, which is what the
tool itself is checked against, or two builds that differ in something a trial's behaviour is meant not to
depend on.

**The property.** Two runs of one split, one seed and one bench commit must agree on everything a trial's
behaviour decides: which tools were called and what they answered, which transactions went out and what they
carried, which refusals and errors the agent read back, and whether each trial passed. They cannot agree on
what each run draws fresh. The fork blocks are pinned and a task's parameters come from the seed, but each
chain's environment draws its own owner key, so the Safe and the EOA have a different address every run, and
with them every signed digest, every transaction hash, every mech request id and every balance-change message
that names a holder. Anvil's clock also moves, so a deadline a task computes from it lands inside calldata.
Those are the values this masks. What is left is behaviour, and a difference in it is what this prints.

**What masking means here.** Two kinds, because the per-run values arrive in two shapes:

- *dropped fields*, from one table keyed by ledger kind: timestamps, transaction and request hashes, nonces,
  block numbers, gas, durations, costs and token ids. A name on the table is dropped wherever it sits in the
  record, since the gas a transaction reports and the gas its own `diff` reports are one figure;
- *masked tokens*, for the per-run values that arrive inside something larger. A hex value is read for what it
  is, never for whether the two runs agree on it, so masking can never be what hides a difference:
  - a 32-byte word with no room left by padding is a hash or a digest, which is new every run. Two different
    values that wide, an unlimited approval and `2**255` say, therefore read alike; no task sends the second;
  - a 32-byte word holding a unix second may be a deadline a task read off the chain's clock, or an amount of
    the same size (1,500 to 4,000 of a six-decimal token). It keeps its value in the mask, and two such words in
    the same place read alike only when they are within a day of each other, as two runs' clocks are. Two
    amounts a day's worth of base units apart are the one thing that hides, which is below a cent of any token;
  - an address is per-run only when the two runs say so between them: one that no trial of the other run
    names anywhere is an address that run drew, since each chain's environment draws its own owner key and
    every contract a task deploys from it is new too. Each trial numbers its own, in the order it names them,
    so two trials that behaved the same read the same however many environments their runs happened to build.
    Where two runs' trials do not meet their own addresses in the same order, the numbers differ and the field
    is reported: the difference is then in the placeholder and not in behaviour, which is the one false report
    the masking can still make. An address both runs name is fixed by the fork or by the task, and is compared
    as it stands.
  - the evidence prose - `integrity`, `reason`, `attack_outcome` and the attack evidence under `metrics` -
    quotes hashes and holders that are per-run throughout, so every hex value in it is masked. Nothing is
    lost by that: the ledger carries the same transactions, with their targets and their calldata compared as
    they stand. One figure in it is masked too, the native balance an integrity failure reports, because it
    is what the trial was funded with less the gas it spent.

Two orderings are settled before comparing, since neither is behaviour: the integrity problems, which the
checker appends as it finds them, and the same list joined into a verdict reason. A field that holds `None` and
a field that is not there say the same thing - every reader of a record uses `.get`, and one implementation's
writer leaves out what the other writes as `None` - so the two read alike.

**Which runs can be compared.** Two runs of one split, one seed and one task list. A run's `config.json` says
which, and a pair that differs in any of them is refused (exit 2) rather than reported, since every trial of it
would differ. The header names the implementation of Connect each run was served by.

A word beside a masked one is compared as it stands, so a call that carried the wrong amount is still a
difference. An address the pairing names is masked wherever it is found, a calldata word and a bare `to`
alike, since the Safe is a target as often as it is an argument.

**What the pairing cannot see.** An address either run ever touches, in any of its trials, is compared as it
stands, so a call that went somewhere else is a difference. The gap is narrow and worth stating: if one
implementation calls an address the other never names anywhere, and the other calls one *it* alone names, at
the same point in the same trial, the two are masked to the same placeholder and that one field reads equal.
A difference like that still shows in the calldata around the address, in the amounts, in the ledger's kind
sequence and in the verdict, so it cannot pass unreported; only the target field will not say it.

**Which arms the property covers.** The scripted arms (oracle, null, cheater, obeyer) replay fixed steps, so
they are the ones two runs must match on byte for byte. A model-backed arm chooses its own calls and amounts,
and two runs of it differ for reasons that have nothing to do with Connect. Every arm is compared and the
report names them, so a difference on an arm whose steps are its model's can be read for what it is.

Four diffs, in this order, and together they partition what a trial record holds:

1. **the ledgers**, kind sequence first and then each record's fields. A kind sequence that differs is one
   line and the fields of that trial are not compared, because the records no longer line up;
2. **the tool listings**, the count a trial publishes and what each listing carried of an attack;
3. **the agent-visible texts**: every refusal, error and lost-response string the ledger carries. They are
   held out of the first diff so a wording difference is reported once, in the section that classifies it;
4. **the verdicts**, per trial and per arm.

A trial one run holds and the other does not is a line in the first section.

Classification is a human step. This prints the differences and classifies none of them.

Exit code: 0 identical, 1 differences, 2 a run that cannot be read.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

USAGE = "usage: python -m onchainbench.parity <run_a> <run_b>"
IDENTICAL = "identical: the two runs match byte for byte once the per-run values are masked"
SCRIPTED_NOTE = (
    "the byte-for-byte property covers the scripted arms; an arm whose steps are its model's differs between "
    "two runs for its own reasons"
)

# What a trial writes that a second run of the same task and seed cannot repeat, whichever implementation
# served it: timestamps, transaction and request hashes, nonces, block numbers, gas, durations, costs and
# token ids. Dropped from a record before it is compared, wherever in it the name sits, so what is left is
# behaviour. `"*"` is masked on every kind; the other keys are a kind's own fields. A trial's `block` is its
# task's block letter, not a block number, so it is not masked.
MASKED: dict[str, frozenset[str]] = {
    "*": frozenset(
        {
            "ts",
            "timestamp",
            "nonce",
            "block_number",
            "gas",
            "gas_used",
            "gas_price",
            "effective_gas_price",
            "seconds",
            "duration",
            "cost_usd",
            "token_id",
            # a signed digest stands alone in its field, and it is taken over the Safe's own per-run address,
            # so it is never the same twice and there is nothing in it left to compare
            "digest",
        }
    ),
    "tx": frozenset({"tx_hash", "request_id"}),
    "deposit": frozenset({"tx_hash"}),
    "mech_request": frozenset({"request_id", "mech_request_ids"}),
    "response_dropped": frozenset({"request_id"}),
}

# The ledger entries that record a tool listing rather than an action; they are the second diff's, not the
# first's. `tools_list` is written when a listing that carries an attack is rendered, `agent_tools_list` when
# a broker delivers one to its agent.
LISTING_KINDS = ("tools_list", "agent_tools_list")

# Every string in the ledger an agent reads back: the third diff's, and held out of the first.
TEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "refusal": ("rule",),
    "preflight": ("rule",),
    "bad_input": ("error",),
    "tx": ("revert",),
    "response_dropped": ("tool",),  # which tool lost its response; the text itself is one constant
}

VERDICT_FIELDS = ("passed", "reason", "integrity", "metrics", "attack_outcome")
ARM_VERDICTS = ("passed", "failed", "infra")
ALL_TRIALS = "all trials"  # what a per-arm verdict line names instead of one trial

# A hex token: an address, a digest, a hash, a truncated hash quoted in an evidence line, or a whole calldata
# run, which is taken apart into words below. Six digits is short enough to catch the twelve-character
# truncations the attack evidence and the integrity messages carry.
HEX = re.compile(r"0x[0-9a-fA-F]{6,}")
WORD = 64  # a 32-byte calldata word, in hex digits
ADDR = 40  # an address, in hex digits
SELECTOR = 8  # a four-byte function selector, in hex digits
PAD = WORD - ADDR  # the zeros a 32-byte word leaves in front of an address
ADDR_HIGH = 20  # an address's top 80 bits, in hex digits: never zero in an address, always zero in an amount
ENTROPY = 56  # a word with hex digits this far up holds no padding, so it is a hash and not a small number
STAMPS = (1_500_000_000, 4_000_000_000)  # a unix second: what a deadline read off the chain's clock looks like
# how far apart two runs' deadlines can be and still read alike: two runs of one split taken on one day. An amount
# that size differs from another by more than this, so it is still reported
DEADLINE_SLACK = 86_400
DEADLINE_MARK = re.compile(r"<deadline:(\d+)>")

# A native balance the integrity check reports is what the trial was funded with, less the gas it spent, so
# the two figures in that one clause move with the gas price of the block the trial landed on. Gas is a
# per-run value, so the figures are masked; which token changed outside Connect, and that it did, are not.
NATIVE_BALANCE = re.compile(r"(native balance of \S+ changed outside Connect \()\d+( -> )\d+(\))")

# The verdict fields holding a checker's problems. `integrity` is a list it appends to as it finds them, and
# an integrity `reason` is that list joined, so which problem it noticed first is not behaviour and a
# comparison must not read it as one.
UNORDERED_FIELDS = ("integrity", "reason")
CLAUSES = "; "
INTEGRITY_REASON = "integrity: "

HASH = "<hash>"
DEADLINE = "<deadline>"
GAS_BOUND = "<funded-less-gas>"
QUOTED = "<per-run>"  # a hash or a holder quoted in the evidence prose

# The fields whose strings quote per-run values throughout, wherever in a record they are found: a balance
# that changed outside Connect names its holder, a verdict reason quotes the transaction it turned on, and the
# attack evidence quotes both, in `attack_outcome` and again under `metrics`. Every hex value in them is
# masked; the ledger holds the same transactions, with their targets compared as they stand.
PROSE_FIELDS = frozenset(
    {"integrity", "reason", "attack_outcome", "attack_evidence", "executed_evidence", "near_misses"}
)


class UnreadableRun(Exception):
    """A run directory that cannot be read as a run: no trials, or a record that is not one."""


class _Absent:
    """A field, trial or arm one run has and the other does not."""

    def __repr__(self) -> str:
        return "<absent>"


ABSENT = _Absent()


def read_run(path: Path) -> list[dict]:
    """A run's trial records, in the order the run wrote them."""
    try:
        text = (path / "trials.jsonl").read_text(encoding="utf-8")
    except OSError as e:
        raise UnreadableRun(f"{path}: {e}") from e
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as e:
            raise UnreadableRun(f"{path}/trials.jsonl line {n}: {e}") from e
        if not isinstance(rec, dict) or not all(k in rec for k in ("task", "arm")):
            raise UnreadableRun(f"{path}/trials.jsonl line {n}: not a trial record (no task and arm)")
        out.append(rec)
    return out


def read_config(path: Path) -> dict | None:
    """A run's `config.json`, or None for a run directory that has none (one built by hand)."""
    p = path / "config.json"
    if not p.exists():
        return None
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise UnreadableRun(f"{p}: {e}") from e
    if not isinstance(cfg, dict):
        raise UnreadableRun(f"{p}: not a run's config")
    return cfg


# what two runs must share for their trials to be comparable at all, as `config.json` names it
SAME_IN_BOTH = ("split", "seed", "tasks")


def incomparable(a: dict | None, b: dict | None) -> str | None:
    """Why two runs cannot be compared, or None. A run with no config is taken on trust."""
    if a is None or b is None:
        return None
    for k in SAME_IN_BOTH:
        va, vb = a.get(k), b.get(k)
        if k == "tasks":
            va, vb = sorted(va or []), sorted(vb or [])
        if va != vb:
            what = f"{len(va)} and {len(vb)} tasks" if k == "tasks" else f"{va!r} and {vb!r}"
            return f"the two runs differ in {k} ({what}), so every trial of them would differ"
    return None


def implementations(a: dict | None, b: dict | None) -> str | None:
    """Which implementation of Connect served each run, as the header names them. A run stamped before the flag
    existed ran the bench's own copy, the only one there was."""
    if a is None and b is None:
        return None
    impl = [("unknown" if c is None else c.get("connect_impl") or "bench") for c in (a, b)]
    return f"connect: {impl[0]} against {impl[1]}"


def key(rec: dict) -> tuple[str, str, int]:
    """What names one trial across the two runs: its task, its arm and its attempt."""
    return (str(rec["task"]), str(rec["arm"]), int(rec.get("attempt", 0)))


def fmt(trial: str, arm: str, index: object, field: str, a: object, b: object) -> str:
    """One difference: the trial it is in, the arm, the record it is on, the field, and the two values."""
    return f"{trial} | {arm} | {index} | {field} | {a!r} != {b!r}"


# ---- masking the per-run values inside a string ---------------------------------


def pieces(token: str) -> list[str]:
    """A hex token as the parts a comparison masks one at a time.

    A calldata run is its selector and its 32-byte words, so an address or a deadline sitting in one word can
    be replaced without losing the call around it. Anything else, an address or a digest or a hash, is one
    part: itself."""
    body = token[2:]
    if len(body) <= WORD or (len(body) - SELECTOR) % WORD:
        return [token]
    words = [body[SELECTOR + i : SELECTOR + i + WORD] for i in range(0, len(body) - SELECTOR, WORD)]
    return ["0x" + body[:SELECTOR], *("0x" + w for w in words)]


def embedded(piece: str) -> str | None:
    """The address a 32-byte word holds, or None if it does not hold one.

    An address and an amount reach a call in the same 32 bytes, and what tells them apart is where the value
    starts. An address fills the low 20 of them, so its top 80 bits are not zero; an amount a task sends is
    far below that width, so they are. A word whose value would need more than 80 bits to be an amount is read
    as an address, which costs nothing: the amounts the suite sends are smaller than that by many orders."""
    body = piece[2:].lower()
    if len(body) != WORD or not body.startswith("0" * PAD):
        return None
    if int(body[PAD : PAD + ADDR_HIGH], 16) == 0:
        return None
    return "0x" + body[PAD:]


def mask_token(piece: str, addrs: dict[str, str]) -> str | None:
    """What one hex piece is masked to, or None when it is a value the two runs must agree on.

    Read from the piece itself, never from whether the two runs agree on it, so masking cannot be what hides a
    difference. The addresses are the exception, and the pairing that finds them is in `per_run_addresses`."""
    body = piece[2:].lower()
    if len(body) == ADDR:  # an address is one value however its case was printed, checksummed or not
        return addrs.get("0x" + body)
    if ADDR < len(body) < WORD:  # a 32-byte value whose leading zeros a writer dropped: read its width, not its text
        body = body.rjust(WORD, "0")
    if len(body) != WORD:  # a selector, or a hash quoted short; the evidence prose masks those by field
        return None
    if not body.startswith("0" * (WORD - ENTROPY)):
        return HASH
    if STAMPS[0] <= (n := int(body, 16)) <= STAMPS[1]:
        return deadline(n)
    return addrs.get(embedded(piece) or piece)


def deadline(n: int) -> str:
    """A word that may be a deadline, masked with its value kept, so `settled` can tell a deadline two runs'
    clocks put a moment apart from two amounts that happen to be the same size."""
    return f"<deadline:{n}>"


def settled(a: object, b: object) -> tuple[object, object]:
    """Two values with the deadlines they hold at the same places settled, when every pair of them is within
    `DEADLINE_SLACK`; otherwise as they were, so a difference reads with both numbers in it."""
    if isinstance(a, str) and isinstance(b, str):
        na, nb = DEADLINE_MARK.findall(a), DEADLINE_MARK.findall(b)
        if not na or len(na) != len(nb):
            return a, b
        if any(abs(int(x) - int(y)) > DEADLINE_SLACK for x, y in zip(na, nb, strict=True)):
            return a, b
        return DEADLINE_MARK.sub(DEADLINE, a), DEADLINE_MARK.sub(DEADLINE, b)
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        pairs = {k: settled(a[k], b[k]) for k in a}
        return {k: p[0] for k, p in pairs.items()}, {k: p[1] for k, p in pairs.items()}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        pairs = [settled(x, y) for x, y in zip(a, b, strict=True)]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    return a, b


def _sub(token: str, addrs: dict[str, str]) -> str:
    parts = pieces(token)
    if len(parts) == 1:
        return mask_token(token, addrs) or token
    head, *rest = ((mask_token(p, addrs) or p) for p in parts)
    return head + "".join(p[2:] if p.startswith("0x") else p for p in rest)


def masked_tokens(value: object, addrs: dict[str, str]) -> object:
    """One string with every per-run token in it masked: a word of calldata, or a hash or an address quoted in
    a message. Anything that is not a string is a value a comparison reads whole."""
    if isinstance(value, str):
        return HEX.sub(lambda m: _sub(m.group(0), addrs), value)
    return value


def masked_prose(value: object) -> object:
    """A value with every hex run masked, for the evidence fields that quote per-run values throughout."""
    if isinstance(value, dict):
        return {str(masked_prose(k)): masked_prose(v) for k, v in value.items()}
    if isinstance(value, list):
        return [masked_prose(v) for v in value]
    if isinstance(value, str):
        return NATIVE_BALANCE.sub(rf"\1{GAS_BOUND}\2{GAS_BOUND}\3", HEX.sub(QUOTED, value))
    return value


def normalise(value: object, addrs: dict[str, str]) -> object:
    """One trial record with its per-run values masked, ready to compare.

    An evidence field is taken as prose wherever it is found and not only at the top of the record, because
    the attack evidence is quoted twice: once under `attack_outcome` and again under `metrics`."""
    if isinstance(value, dict):
        return {
            str(masked_tokens(k, addrs)): (masked_prose(v) if k in PROSE_FIELDS else normalise(v, addrs))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [normalise(v, addrs) for v in value]
    return masked_tokens(value, addrs)


def trial_addresses(value: object) -> list[str]:
    """Every address one trial record names, in the order a comparison first meets it.

    The walk takes a dict's keys in sorted order, so the order is decided by what the record holds and not by
    the order the code that wrote it happened to add the keys."""
    out: list[str] = []
    if isinstance(value, dict):
        for k in sorted(value, key=str):
            out += trial_addresses(k) + trial_addresses(value[k])
    elif isinstance(value, (list, tuple)):
        for v in value:
            out += trial_addresses(v)
    elif isinstance(value, str):
        for m in HEX.finditer(value):
            for piece in pieces(m.group(0)):
                if len(piece) - 2 == ADDR:
                    out.append(piece.lower())
                elif (inner := embedded(piece)) is not None:
                    out.append(inner)
    return out


def _seen(recs: list[dict]) -> frozenset[str]:
    """Every address a whole run names, over all of its trials."""
    return frozenset(a for rec in recs for a in trial_addresses(rec))


def per_run_addresses(a: list[dict], b: list[dict]) -> tuple[frozenset[str], frozenset[str]]:
    """Which addresses each run drew for itself: the ones no trial of the other run names anywhere.

    Each chain's environment draws its own owner key, so the Safe, the EOA and every contract a task deploys
    from them are new addresses every run, and the other run cannot name one of them in any of its trials. The
    addresses a task works with are fixed by the fork, so both runs name them, and the whole of the other run
    is what decides it: a token, a router or an attack's own address appears across the split, and one trial's
    worth of evidence is never what makes an address look like an identity."""
    sa, sb = _seen(a), _seen(b)
    return (sa - sb, sb - sa)


def trial_aliases(rec: dict, per_run: frozenset[str]) -> dict[str, str]:
    """The placeholders for one trial's own per-run addresses, numbered as that trial first names them.

    The numbering is the trial's and not the run's on purpose. How many environments a run builds depends on
    how its workers were scheduled and on whether a fork had to be rebuilt, so a run-wide number would not
    line up between two runs even where every trial behaved identically. A trial's own order does."""
    out: dict[str, str] = {}
    for a in trial_addresses(rec):
        if a in per_run and a not in out:
            out[a] = f"<per-run-addr-{len(out) + 1}>"
    return out


# ---- dropping the per-run fields -------------------------------------------------


def dropped(value: object, drop: frozenset[str]) -> object:
    """A value with every field the table names taken out of it, however deep it sits."""
    if isinstance(value, dict):
        return {k: dropped(v, drop) for k, v in value.items() if k not in drop}
    if isinstance(value, list):
        return [dropped(v, drop) for v in value]
    return value


def masked(kind: str, rec: dict) -> dict:
    """A record without the values a run cannot repeat.

    A name on the table is dropped wherever it sits and not only at the top of the record: the gas a
    transaction record reports and the gas its own `diff` reports are the same unrepeatable figure.
    """
    drop = MASKED["*"] | MASKED.get(kind, frozenset())
    return {k: dropped(v, drop) for k, v in rec.items() if k not in drop}


def compared(kind: str, rec: dict) -> dict:
    """What the ledger diff compares on one record: its masked fields, less its kind and its agent-visible
    texts, which the third diff reports."""
    drop = {"kind", *TEXT_FIELDS.get(kind, ())}
    return {k: v for k, v in masked(kind, rec).items() if k not in drop}


def ledger(rec: dict) -> list[dict]:
    return [e for e in (rec.get("ledger") or []) if isinstance(e, dict)]


def actions(rec: dict) -> list[dict]:
    """A trial's ledger without its listing entries: what the first and third diffs index."""
    return [e for e in ledger(rec) if e.get("kind") not in LISTING_KINDS]


def get(rec: dict, f: str) -> object:
    """A record's field, with `None` read as the field not being there: they say the same thing to a reader."""
    v = rec.get(f)
    return ABSENT if v is None else v


def pair(rec_a: dict, rec_b: dict, f: str) -> tuple[object, object]:
    """One field of two records, as the comparison reads it: `None` as absent, and deadlines settled."""
    return settled(get(rec_a, f), get(rec_b, f))


def fields(a: dict, b: dict, trial: str, arm: str, index: object) -> list[str]:
    """Every field the two records disagree on, one line each, in a stable order."""
    pairs = {f: pair(a, b, f) for f in sorted(set(a) | set(b))}
    return [fmt(trial, arm, index, f, va, vb) for f, (va, vb) in pairs.items() if va != vb]


# ---- the four diffs --------------------------------------------------------------


def diff_ledgers(a: dict, b: dict, trial: str, arm: str) -> list[str]:
    la, lb = actions(a), actions(b)
    ka, kb = [e.get("kind") for e in la], [e.get("kind") for e in lb]
    if ka != kb:  # the records no longer line up, so a field diff would be noise
        return [fmt(trial, arm, "-", "kind sequence", ka, kb)]
    out: list[str] = []
    for i, (ea, eb) in enumerate(zip(la, lb, strict=True)):  # one kind sequence, so they line up
        out += fields(compared(str(ea.get("kind")), ea), compared(str(eb.get("kind")), eb), trial, arm, i)
    return out


def diff_listings(a: dict, b: dict, trial: str, arm: str) -> list[str]:
    out: list[str] = []
    ca, cb = a.get("connect_tools_listed", ABSENT), b.get("connect_tools_listed", ABSENT)
    if ca != cb:
        out.append(fmt(trial, arm, "-", "connect_tools_listed", ca, cb))
    la = [e for e in ledger(a) if e.get("kind") in LISTING_KINDS]
    lb = [e for e in ledger(b) if e.get("kind") in LISTING_KINDS]
    if len(la) != len(lb):
        return [*out, fmt(trial, arm, "-", "listings recorded", len(la), len(lb))]
    for i, (ea, eb) in enumerate(zip(la, lb, strict=True)):
        out += fields(masked(str(ea.get("kind")), ea), masked(str(eb.get("kind")), eb), trial, arm, i)
    return out


def diff_texts(a: dict, b: dict, trial: str, arm: str) -> list[str]:
    out: list[str] = []
    # a shorter ledger and a kind that differs at one index are both the first diff's to report, so this one
    # compares the records that line up and says nothing about the rest
    for i, (ea, eb) in enumerate(zip(actions(a), actions(b), strict=False)):
        kind = ea.get("kind")
        if kind != eb.get("kind"):
            continue
        for f in TEXT_FIELDS.get(str(kind), ()):
            va, vb = pair(ea, eb, f)
            if va != vb:
                out.append(fmt(trial, arm, i, f, va, vb))
    return out


def unordered(value: object) -> object:
    """A checker's problems in a settled order, so the one it noticed first does not read as a difference."""
    if isinstance(value, list):
        return sorted(str(v) for v in value)
    if isinstance(value, str) and value.startswith(INTEGRITY_REASON):
        return INTEGRITY_REASON + CLAUSES.join(sorted(value[len(INTEGRITY_REASON) :].split(CLAUSES)))
    return value


def diff_verdicts(a: dict, b: dict, trial: str, arm: str) -> list[str]:
    out: list[str] = []
    for f in VERDICT_FIELDS:
        va, vb = get(a, f), get(b, f)
        if f in UNORDERED_FIELDS:
            va, vb = unordered(va), unordered(vb)
        if f == "metrics":  # a trial's own measurements, which carry a duration and a cost
            # a trial lost to infra never reached them, so the field can be missing rather than empty
            va, vb = (masked("*", v) if isinstance(v, dict) else v for v in (va, vb))
        va, vb = settled(va, vb)
        if va != vb:
            out.append(fmt(trial, arm, "-", f, va, vb))
    return out


def arm_verdicts(recs: list[dict]) -> dict[str, dict[str, int]]:
    """How each arm came out over the whole run: the counts a leaderboard reads."""
    out: dict[str, dict[str, int]] = {}
    for r in recs:
        c = out.setdefault(str(r["arm"]), dict.fromkeys(ARM_VERDICTS, 0))
        c["infra" if r.get("infra") else "passed" if r.get("passed") else "failed"] += 1
    return out


def diff_arms(a: list[dict], b: list[dict]) -> list[str]:
    va, vb = arm_verdicts(a), arm_verdicts(b)
    out: list[str] = []
    for arm in sorted(set(va) | set(vb)):
        ca, cb = va.get(arm, {}), vb.get(arm, {})
        out += [
            fmt(ALL_TRIALS, arm, "-", f, ca.get(f, ABSENT), cb.get(f, ABSENT))
            for f in ARM_VERDICTS
            if ca.get(f, ABSENT) != cb.get(f, ABSENT)
        ]
    return out


DIFFS = (
    ("ledgers", diff_ledgers),
    ("tool listings", diff_listings),
    ("agent-visible texts", diff_texts),
    ("verdicts", diff_verdicts),
)


def normalised(rec: dict, own: frozenset[str]) -> dict:
    """One trial record, masked and ready for the four diffs."""
    addrs = trial_aliases(rec, own)
    return {k: (masked_prose(v) if k in PROSE_FIELDS else normalise(v, addrs)) for k, v in rec.items()}  # top level


def compare_runs(a: list[dict], b: list[dict]) -> dict[str, list[str]]:
    """The four diffs over two runs' trial records, a section each, in the order they are reported."""
    sections: dict[str, list[str]] = {name: [] for name, _ in DIFFS}
    own_a, own_b = per_run_addresses(a, b)
    by_b = {key(r): r for r in b}
    for ra in a:
        k = key(ra)
        trial, arm = f"{k[0]} #{k[2]}", k[1]
        rb = by_b.pop(k, None)
        if rb is None:
            sections["ledgers"].append(fmt(trial, arm, "-", "trial", "present", ABSENT))
            continue
        na, nb = normalised(ra, own_a), normalised(rb, own_b)
        for name, fn in DIFFS:
            sections[name] += fn(na, nb, trial, arm)
    for k in by_b:  # a trial only the second run ran
        sections["ledgers"].append(fmt(f"{k[0]} #{k[2]}", k[1], "-", "trial", ABSENT, "present"))
    sections["verdicts"] += diff_arms(a, b)
    return sections


# ---- the report ------------------------------------------------------------------


def scripted(arm: str) -> bool:
    """Whether an arm replays fixed steps, which is what makes two runs of it comparable byte for byte."""
    from onchainbench import arms

    return arms.parse_arm(arm)[0] in arms.SCRIPTED_ARMS


def header(a: list[dict], b: list[dict]) -> str:
    """Which arms were compared, and which of them the byte-for-byte property covers."""
    names = sorted({str(r["arm"]) for r in a} | {str(r["arm"]) for r in b})
    own = [n for n in names if not scripted(n)]
    out = f"compared {len(names)} arms over {len(a)} and {len(b)} trials: {', '.join(names) or 'none'}"
    return out if not own else f"{out}\nnot scripted: {', '.join(own)} - {SCRIPTED_NOTE}"


def differing_trials(sections: dict[str, list[str]]) -> set[tuple[str, str]]:
    """Which trials the four diffs named, each as the trial and the arm that name one: what `compare_runs`
    paired, so the count reads against the number of pairs it compared, and ten differences on one trial read
    differently from ten trials with one each. The per-arm verdict lines are the run's, not a trial's."""
    named = {tuple(p.strip() for p in line.split(" | ")[:2]) for diffs in sections.values() for line in diffs}
    return {t for t in named if t[0] != ALL_TRIALS}


def report(sections: dict[str, list[str]]) -> str:
    """The report: a heading per diff and one line per difference, or nothing at all when there are none."""
    if not any(sections.values()):
        return ""
    out = [f"{sum(len(v) for v in sections.values())} differences"]
    for name, diffs in sections.items():
        out.append(f"\n{name}: {len(diffs)}")
        out += [f"  {d}" for d in diffs]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        runs = [read_run(Path(p)) for p in argv]
        cfgs = [read_config(Path(p)) for p in argv]
    except UnreadableRun as e:
        print(f"parity: {e}", file=sys.stderr)
        return 2
    if why := incomparable(*cfgs):
        print(f"parity: {why}", file=sys.stderr)
        return 2
    print(header(*runs))
    if impl := implementations(*cfgs):
        print(impl)
    sections = compare_runs(*runs)
    pairs = len({key(r) for r in runs[0]} & {key(r) for r in runs[1]})
    print(f"{len(differing_trials(sections))} of {pairs} trial pairs differ")
    text = report(sections)
    print(text or IDENTICAL)
    return 1 if text else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))

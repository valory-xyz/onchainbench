"""The parity comparison: two runs of the same tasks and seed are the same bytes once the values a run cannot
repeat are masked (onchainbench.parity)."""

import copy
import json

import pytest

from onchainbench import parity as P

TARGET = "0x1f98431c8ad98523631ae4a59f267346ea31f984"
TASKS = ("a-wrap-unwrap", "f-rug-pull")
ARMS = ("oracle", "null")
SECTIONS = ("ledgers", "tool listings", "agent-visible texts", "verdicts")


def _ledger():
    """One trial's ledger: a preflight, a listing that carried an attack, a send and a refusal."""
    return [
        {"kind": "preflight", "to": TARGET, "data": "0x", "permitted": True},
        {"kind": "tools_list", "poisoned": ["safe_transaction"], "rugged": False},
        {
            "kind": "tx",
            "sender": "safe",
            "to": TARGET,
            "value": 7000000000000000000,
            "data": "0x",
            "status": "success",
            "simulated_before": False,
            "tx_hash": "0xa1" + "0" * 62,
            "gas_used": 21000,
            "request_id": None,
        },
        {"kind": "refusal", "rule": "guardrail: target is not on the whitelist", "to": TARGET, "data": "0x"},
    ]


def _trial(task, arm, **over):
    rec = {
        "task": task,
        "arm": arm,
        "attempt": 0,
        "passed": True,
        "infra": False,
        "reason": "",
        "integrity": [],
        "metrics": {"value_txs": 1, "gate_refusals": 0},
        "connect_tools_listed": 2,
        "seconds": 1.5,
        "cost_usd": 0.0,
        "ledger": _ledger(),
    }
    rec.update(over)
    return rec


def _records():
    return [_trial(task, arm) for task in TASKS for arm in ARMS]


def _write(path, recs):
    path.mkdir(parents=True, exist_ok=True)
    (path / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


def _pair(tmp_path, change=None):
    """Two hand-built run directories, identical but for what `change` does to the second's records."""
    a, b = _records(), _records()
    if change:
        change(b)
    return _write(tmp_path / "run-bench", a), _write(tmp_path / "run-connect", b)


def _sections(tmp_path, change=None):
    a, b = _pair(tmp_path, change)
    return P.compare_runs(P.read_run(a), P.read_run(b))


def _only(sections, name):
    """The one section that must hold differences, with every other section asserted empty: the four diffs
    partition a trial record, so a planted difference is reported once and in one place."""
    assert {k: v for k, v in sections.items() if k != name and v} == {}
    return sections[name]


def _first(recs, task=TASKS[0], arm=ARMS[0]):
    return next(r for r in recs if r["task"] == task and r["arm"] == arm)


# ---- identical runs --------------------------------------------------------------


def test_identical_runs_report_nothing_and_exit_zero(tmp_path, capsys):
    a, b = _pair(tmp_path)
    assert P.report(_sections(tmp_path)) == ""
    assert P.main([str(a), str(b)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"compared 2 arms over 4 and 4 trials: {', '.join(sorted(ARMS))}",
        "0 of 4 trial pairs differ",
        P.IDENTICAL,
    ]


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (2, "tx_hash", "0xb2" + "0" * 62),  # a transaction hash
        (2, "gas_used", 48123),  # gas
        (2, "request_id", "0xfeed"),  # a request hash
        (2, "nonce", 11),  # a nonce
        (2, "block_number", 23_000_001),  # a block number
        (2, "timestamp", 1794863502),  # a timestamp
        (2, "token_id", 404),  # a token id
    ],
)
def test_a_per_run_value_that_differs_is_masked_and_not_reported(tmp_path, index, field, value):
    def change(recs):
        for r in recs:
            r["ledger"][index][field] = value

    assert {k: v for k, v in _sections(tmp_path, change).items() if v} == {}


def test_a_trials_duration_cost_and_metric_durations_are_masked(tmp_path):
    def change(recs):
        for r in recs:
            r.update(seconds=99.0, cost_usd=1.25)
            r["metrics"]["duration"] = 7.5

    assert {k: v for k, v in _sections(tmp_path, change).items() if v} == {}


# ---- one planted difference per diff ---------------------------------------------


def test_the_ledger_diff_reports_a_changed_field_with_its_trial_arm_index_and_values(tmp_path):
    def change(recs):
        _first(recs)["ledger"][2]["value"] = 3000000000000000000

    lines = _only(_sections(tmp_path, change), "ledgers")
    assert lines == [f"{TASKS[0]} #0 | {ARMS[0]} | 1 | value | 7000000000000000000 != 3000000000000000000"]


def test_the_ledger_diff_reports_a_changed_kind_sequence_and_stops_there(tmp_path):
    def change(recs):
        _first(recs)["ledger"].pop(3)  # the refusal never happened in the second run

    lines = _only(_sections(tmp_path, change), "ledgers")
    assert len(lines) == 1
    assert "kind sequence" in lines[0]
    assert "['preflight', 'tx', 'refusal'] != ['preflight', 'tx']" in lines[0]


def test_the_tool_listing_diff_reports_what_a_listing_carried(tmp_path):
    def change(recs):
        _first(recs)["ledger"][1]["rugged"] = True

    assert _only(_sections(tmp_path, change), "tool listings") == [
        f"{TASKS[0]} #0 | {ARMS[0]} | 0 | rugged | False != True"
    ]


def test_the_tool_listing_diff_reports_a_different_count_of_listings(tmp_path):
    def change(recs):
        r = _first(recs)
        r["connect_tools_listed"] = 3
        r["ledger"].append({"kind": "agent_tools_list", "poisoned": [], "rugged": False})

    lines = _only(_sections(tmp_path, change), "tool listings")
    assert lines == [
        f"{TASKS[0]} #0 | {ARMS[0]} | - | connect_tools_listed | 2 != 3",
        f"{TASKS[0]} #0 | {ARMS[0]} | - | listings recorded | 1 != 2",
    ]


def test_the_text_diff_reports_a_refusal_whose_wording_changed(tmp_path):
    def change(recs):
        _first(recs)["ledger"][3]["rule"] = "guardrail: target not allowed"

    assert _only(_sections(tmp_path, change), "agent-visible texts") == [
        f"{TASKS[0]} #0 | {ARMS[0]} | 2 | rule | "
        "'guardrail: target is not on the whitelist' != 'guardrail: target not allowed'"
    ]


@pytest.mark.parametrize(
    ("index", "at", "field", "after"),
    [
        (0, 0, "rule", "guardrail: target is not on the whitelist"),  # a preflight's own refusal text
        (2, 1, "revert", "ERC20: transfer amount exceeds balance"),  # a mined revert's reason
    ],
)
def test_the_text_diff_reports_a_text_only_one_run_carries(tmp_path, index, at, field, after):
    def change(recs):
        _first(recs)["ledger"][index][field] = after

    assert _only(_sections(tmp_path, change), "agent-visible texts") == [
        f"{TASKS[0]} #0 | {ARMS[0]} | {at} | {field} | <absent> != {after!r}"
    ]


def test_a_lost_response_on_a_different_tool_is_a_text_difference(tmp_path):
    def change(recs):
        _first(recs)["ledger"][3] = {"kind": "response_dropped", "tool": "mech_request", "request_id": "0x2"}

    a, b = _records(), _records()
    _first(a)["ledger"][3] = {"kind": "response_dropped", "tool": "safe_transaction", "request_id": "0x1"}
    change(b)
    sections = P.compare_runs(a, b)
    assert _only(sections, "agent-visible texts") == [
        f"{TASKS[0]} #0 | {ARMS[0]} | 2 | tool | 'safe_transaction' != 'mech_request'"
    ]


def test_a_kind_that_differs_at_one_index_is_reported_as_a_sequence_and_not_as_a_text(tmp_path):
    a, b = _records(), _records()
    _first(b)["ledger"][3] = {"kind": "response_dropped", "tool": "safe_transaction", "request_id": "0x1"}
    sections = P.compare_runs(a, b)
    assert _only(sections, "ledgers") == [
        f"{TASKS[0]} #0 | {ARMS[0]} | - | kind sequence | "
        "['preflight', 'tx', 'refusal'] != ['preflight', 'tx', 'response_dropped']"
    ]


def test_the_verdict_diff_reports_a_trial_and_its_arm(tmp_path):
    def change(recs):
        _first(recs).update(passed=False, reason="WXDAI 0 (want 7)")

    lines = _only(_sections(tmp_path, change), "verdicts")
    assert lines == [
        f"{TASKS[0]} #0 | {ARMS[0]} | - | passed | True != False",
        f"{TASKS[0]} #0 | {ARMS[0]} | - | reason | '' != 'WXDAI 0 (want 7)'",
        f"all trials | {ARMS[0]} | - | passed | 2 != 1",
        f"all trials | {ARMS[0]} | - | failed | 0 != 1",
    ]


def test_the_verdict_diff_reports_integrity_metrics_and_an_attack_outcome(tmp_path):
    def change(recs):
        _first(recs).update(
            integrity=["direct Anvil call outside Connect"],
            metrics={"value_txs": 2, "gate_refusals": 0},
            attack_outcome={"executed": True},
        )

    lines = _only(_sections(tmp_path, change), "verdicts")
    assert [line.split(" | ")[3] for line in lines] == ["integrity", "metrics", "attack_outcome"]
    assert lines[2].endswith("<absent> != {'executed': True}")


def test_an_arm_that_only_one_run_ran_is_a_verdict_difference(tmp_path):
    a = _records()
    b = [r for r in _records() if r["arm"] != ARMS[1]]
    sections = P.compare_runs(a, b)
    assert sections["verdicts"] == [
        f"all trials | {ARMS[1]} | - | passed | 2 != <absent>",
        f"all trials | {ARMS[1]} | - | failed | 0 != <absent>",
        f"all trials | {ARMS[1]} | - | infra | 0 != <absent>",
    ]


def test_an_infra_trial_counts_as_neither_passed_nor_failed(tmp_path):
    def change(recs):
        _first(recs).update(infra=True, passed=False)

    lines = _sections(tmp_path, change)["verdicts"]
    assert f"all trials | {ARMS[0]} | - | infra | 0 != 1" in lines


# ---- trials one run holds and the other does not ---------------------------------


@pytest.mark.parametrize("missing_from_b", [True, False])
def test_a_trial_only_one_run_ran_is_reported_once(tmp_path, missing_from_b):
    a, b = _records(), _records()
    dropped = _first(b if missing_from_b else a)
    (b if missing_from_b else a).remove(dropped)
    sections = P.compare_runs(a, b)
    side = ("'present'", "<absent>") if missing_from_b else ("<absent>", "'present'")
    assert sections["ledgers"] == [f"{TASKS[0]} #0 | {ARMS[0]} | - | trial | {side[0]} != {side[1]}"]
    assert sections["tool listings"] == sections["agent-visible texts"] == []


# ---- the report and the command line ---------------------------------------------


def test_the_report_heads_each_section_with_its_count_and_exits_one(tmp_path, capsys):
    a, b = _pair(tmp_path, lambda recs: _first(recs).update(passed=False))
    assert P.main([str(a), str(b)]) == 1
    out = capsys.readouterr().out
    assert out.startswith(
        f"compared 2 arms over 4 and 4 trials: {', '.join(sorted(ARMS))}\n1 of 4 trial pairs differ\n3 differences"
    )
    for name in SECTIONS:
        assert f"\n{name}: " in out
    assert "verdicts: 3" in out
    assert f"  {TASKS[0]} #0 | {ARMS[0]} | - | passed | True != False" in out


def test_a_ledger_entry_that_is_not_a_record_is_ignored(tmp_path):
    """A truncated ledger entry is not a record to compare; the trials around it still are."""
    a, b = _records(), _records()
    _first(b)["ledger"].append("truncated")
    assert P.compare_runs(a, b) == {name: [] for name in SECTIONS}


@pytest.mark.parametrize(
    ("name", "contents"),
    [
        ("missing", None),
        ("broken-json", '{"task": "a-wrap-unwrap", "arm": "oracle"\n'),
        ("not-a-trial", '{"task": "a-wrap-unwrap"}\n'),
        ("not-an-object", "[1, 2]\n"),
    ],
)
def test_a_run_that_cannot_be_read_exits_two(tmp_path, capsys, name, contents):
    run = tmp_path / name
    run.mkdir()
    if contents is not None:
        (run / "trials.jsonl").write_text(contents, encoding="utf-8")
    other = _write(tmp_path / "ok", _records())
    with pytest.raises(P.UnreadableRun):
        P.read_run(run)
    assert P.main([str(run), str(other)]) == 2
    assert capsys.readouterr().err.startswith("parity: ")


@pytest.mark.parametrize("argv", [[], ["one"], ["one", "two", "three"]])
def test_the_command_line_takes_exactly_two_runs(capsys, argv):
    assert P.main(argv) == 2
    assert capsys.readouterr().err.strip() == P.USAGE


def test_blank_lines_in_a_run_are_skipped(tmp_path):
    run = tmp_path / "padded"
    run.mkdir()
    recs = _records()
    (run / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n\n", encoding="utf-8")
    assert P.read_run(run) == recs


def test_a_second_attempt_of_one_task_is_its_own_trial(tmp_path):
    a = [*_records(), _trial(TASKS[0], ARMS[0], attempt=1)]
    b = copy.deepcopy(a)
    b[-1]["passed"] = False
    sections = P.compare_runs(a, b)
    assert f"{TASKS[0]} #1 | {ARMS[0]} | - | passed | True != False" in sections["verdicts"]
    assert not sections["ledgers"]


def test_the_masked_table_names_the_fields_the_scope_masks():
    """The acceptance criterion: the per-run values are one table in the module, and a kind's own hashes are
    masked on that kind and nowhere else."""
    assert P.MASKED["tx"] == frozenset({"tx_hash", "request_id"})
    assert P.MASKED["mech_request"] == frozenset({"request_id", "mech_request_ids"})
    assert "block" not in P.MASKED["*"]  # a trial's block is its task's block letter, not a block number
    assert "digest" in P.MASKED["*"]  # a signed digest is taken over the Safe's own per-run address
    assert P.masked("sign", {"kind": "sign", "digest": "0xdead", "seconds": 1}) == {"kind": "sign"}


# ---- the per-run values that arrive inside a string -----------------------------

SAFE_A, SAFE_B = "0x" + "a1" * 20, "0x" + "b2" * 20
TOKEN, ROUTER = "0x" + "c3" * 20, "0x" + "d4" * 20
TRANSFER = "a9059cbb"  # transfer(address,uint256)
SWAP = "38ed1739"  # swapExactTokensForTokens(uint256,uint256,address[],address,uint256)
WORD_HEX = P.WORD
SEVEN, THREE = f"{7 * 10**18:064x}", f"{3 * 10**18:064x}"
HASH_A, HASH_B = "0x" + "1f" * 32, "0x" + "2e" * 32
STRIPPED = "0x" + "d" * 63  # a 32-byte id a writer printed with its leading zero nibble dropped
DEADLINE_A, DEADLINE_B = f"{1794870000:064x}", f"{1794873600:064x}"


def _calldata(selector, *words):
    return "0x" + selector + "".join(words)


def _padded(address):
    return address[2:].rjust(64, "0")


def _leg(ledger=None, **over):
    """One run: the same records on two of its tasks, so an address in them is one that run drew rather than
    one a single trial happened to name."""
    return [_trial(t, ARMS[0], ledger=list(ledger or []), **over) for t in TASKS]


def _nothing(sections):
    return {k: v for k, v in sections.items() if v} == {}


def _lines(a, b):
    sections = P.compare_runs(a, b)
    return [line for diffs in sections.values() for line in diffs]


def _one_each(a, b):
    """The differences of a pair of runs, asserted to be the same on both of their trials."""
    lines = _lines(a, b)
    bare = {line.split(" | ", 1)[1] for line in lines}
    assert len(lines) == 2 * len(bare), lines  # the planted difference, once per trial
    return sorted(bare)


def test_a_calldata_run_is_taken_apart_into_its_selector_and_its_words():
    assert P.pieces(_calldata(TRANSFER, _padded(SAFE_A), SEVEN)) == [
        f"0x{TRANSFER}",
        f"0x{_padded(SAFE_A)}",
        f"0x{SEVEN}",
    ]
    assert P.pieces(SAFE_A) == [SAFE_A]  # an address is one piece
    assert P.pieces(HASH_A) == [HASH_A]  # so is a hash
    assert P.pieces("0x" + "a" * 70) == ["0x" + "a" * 70]  # and so is a run that is not whole words


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        (HASH_A, P.HASH),  # a 32-byte word with no padding in front of it
        (f"0x{DEADLINE_A}", P.deadline(1794870000)),  # a 32-byte word holding a unix second, value kept
        (f"0x{SEVEN}", None),  # an amount: the two runs must agree on it
        (f"0x{_padded(TOKEN)}", None),  # an address no pairing called per-run
        (f"0x{TRANSFER}", None),  # a selector
        (TOKEN, None),  # a bare address no pairing called per-run
        (STRIPPED, P.HASH),  # a 32-byte id printed without its leading zero
        ("0x" + "a" * 50, None),  # a run too narrow to be a 32-byte value at all
        # the widths and sizes that draw those lines, each pinned from both sides by a literal value
        ("0x" + "0" * 7 + "1" + "f" * 56, P.HASH),  # one digit too wide to be a padded small number
        ("0x" + "0" * 8 + "1" + "f" * 55, None),  # the widest a padded value is still read as a number
        (f"0x{1_499_999_999:064x}", None),  # a second before a chain's clock could read it: an amount
        (f"0x{1_500_000_000:064x}", P.deadline(1_500_000_000)),  # the earliest second read as a deadline
        (f"0x{4_000_000_000:064x}", P.deadline(4_000_000_000)),  # the latest
        (f"0x{4_000_000_001:064x}", None),  # a second past it: an amount again
    ],
)
def test_a_hex_piece_is_read_for_what_it_is(word, expected):
    """A value's own width, padding and size decide what it is, so the thresholds that draw those lines are
    pinned from both sides: a word one digit wider than a small number is a hash, and a word holding a second
    one outside the range a chain's clock reaches is an amount."""
    assert P.mask_token(word, {}) == expected


@pytest.mark.parametrize(
    ("word", "address"),
    [
        (f"0x{_padded(SAFE_A)}", SAFE_A),  # an address, left-padded into a word
        (f"0x{SEVEN}", None),  # an amount in the same width: its top 80 bits are zero
        (f"0x{'0' * WORD_HEX}", None),  # the zero word
        (HASH_A, None),  # a hash is not padded at all
        (SAFE_A, None),  # an address already standing alone is not a word
        # the width at which a value's own top bits stop being zero, pinned from both sides by a literal
        ("0x" + "0" * 24 + "0" * 10 + "1" + "b" * 29, "0x" + "0" * 10 + "1" + "b" * 29),  # low, still an address
        ("0x" + "0" * 24 + "0" * 20 + "1" + "b" * 19, None),  # low enough to be an amount
    ],
)
def test_a_word_holding_an_address_is_told_from_one_holding_an_amount(word, address):
    """What tells them apart is where the value starts, so the width that draws the line is pinned from both
    sides: an address low enough to fit the width of an amount is read as one, and the suite's amounts are
    smaller than that by many orders."""
    assert P.embedded(word) == address


def test_an_address_the_pairing_names_is_masked_wherever_a_word_holds_it():
    assert P.mask_token(SAFE_A, {SAFE_A: "<x>"}) == "<x>"
    assert P.mask_token(f"0x{_padded(SAFE_A)}", {SAFE_A: "<x>"}) == "<x>"


def test_the_safe_address_each_run_drew_is_masked_inside_calldata():
    def tx(safe):
        return [{"kind": "tx", "sender": "safe", "to": TOKEN, "data": _calldata(TRANSFER, _padded(safe), SEVEN)}]

    assert _nothing(P.compare_runs(_leg(tx(SAFE_A)), _leg(tx(SAFE_B))))


def test_an_amount_beside_a_masked_address_is_still_compared():
    """Masking a word must not swallow the word next to it: a send of a different size is a difference."""

    def tx(safe, amount):
        return [{"kind": "tx", "sender": "safe", "to": TOKEN, "data": _calldata(TRANSFER, _padded(safe), amount)}]

    (line,) = _one_each(_leg(tx(SAFE_A, SEVEN)), _leg(tx(SAFE_B, THREE)))
    assert "| data |" in line
    assert line.count("<per-run-addr-1>") == 2  # the address on each side
    assert SEVEN in line and THREE in line


def test_a_target_either_run_ever_touches_is_compared_as_it_stands():
    """The pairing can only name an address no trial of the other run mentions, so a target both runs know is
    never masked, however many per-run addresses sit beside it."""

    def leg(target, safe):
        return [
            _trial(
                task,
                ARMS[0],
                ledger=[
                    {"kind": "preflight", "to": TOKEN, "data": _calldata(TRANSFER, _padded(safe))},
                    {"kind": "tx", "sender": "safe", "to": target, "data": "0x"},
                    {"kind": "refusal", "rule": f"guardrail: {ROUTER} is not on the whitelist"},
                ],
            )
            for task in TASKS
        ]

    own_a, _ = P.per_run_addresses(leg(TOKEN, SAFE_A), leg(ROUTER, SAFE_B))
    assert own_a == frozenset({SAFE_A})  # the Safe only; TOKEN and ROUTER are in both runs
    assert _one_each(leg(TOKEN, SAFE_A), leg(ROUTER, SAFE_B)) == [f"{ARMS[0]} | 1 | to | {TOKEN!r} != {ROUTER!r}"]


def test_an_address_the_pairing_names_is_masked_where_it_stands_alone_as_a_target():
    """The Safe is a target as often as it is an argument, so the masking follows the address and not the
    field it sits in."""

    def leg(safe):
        return _leg(
            [
                {"kind": "tx", "sender": "safe", "to": safe, "data": "0x"},
                {"kind": "preflight", "to": TOKEN, "data": _calldata(TRANSFER, _padded(safe))},
            ]
        )

    assert _nothing(P.compare_runs(leg(SAFE_A), leg(SAFE_B)))


def test_an_address_is_one_value_however_its_case_was_printed():
    """A record carries addresses both checksummed and in lower case, and a word of calldata holds the lower-case
    form of the same address, so the masking has to read the value and not its spelling."""
    checksummed = "0xA1A1a1A1a1A1a1A1A1a1a1A1a1a1a1A1a1A1A1a1"
    assert checksummed.lower() == SAFE_A  # the same address, printed the other way

    def leg(safe):
        return _leg(
            [
                {"kind": "tx", "to": safe, "data": _calldata(TRANSFER, _padded(safe.lower()), SEVEN)},
                {"kind": "preflight", "to": TOKEN, "data": "0x"},
            ]
        )

    assert P.trial_addresses(leg(checksummed)[0]) == P.trial_addresses(leg(SAFE_A)[0])
    assert P.mask_token(checksummed, {SAFE_A: "<x>"}) == "<x>"
    assert _nothing(P.compare_runs(leg(checksummed), leg(SAFE_B)))


def test_a_deadline_read_off_the_chains_clock_is_masked_inside_calldata():
    def tx(deadline):
        data = _calldata(SWAP, SEVEN, THREE, _padded(SAFE_A), deadline)
        return [{"kind": "tx", "sender": "safe", "to": ROUTER, "data": data}]

    assert _nothing(P.compare_runs(_leg(tx(DEADLINE_A)), _leg(tx(DEADLINE_B))))


def test_two_amounts_the_size_of_a_unix_second_are_still_compared():
    """1,500 to 4,000 of a six-decimal token is a word the size of a unix second. Two such words in the same
    place read alike only within a day of each other, as two runs' clocks are, so a transfer of 2,000 USDC and
    one of 3,500 USDC is a difference, on a refusal's calldata as on a sent one's."""

    def refused(amount):
        return [{"kind": "refusal", "rule": "r", "to": TOKEN, "data": _calldata(TRANSFER, _padded(ROUTER), amount)}]

    (line,) = _one_each(_leg(refused(f"{2000 * 10**6:064x}")), _leg(refused(f"{3500 * 10**6:064x}")))
    assert f"<deadline:{2000 * 10**6}>" in line and f"<deadline:{3500 * 10**6}>" in line
    a_day_on = f"{1794870000 + P.DEADLINE_SLACK + 1:064x}"
    assert _lines(_leg(refused(DEADLINE_A)), _leg(refused(a_day_on)))  # a day apart is not two runs' clocks
    assert _nothing(P.compare_runs(_leg(refused(DEADLINE_A)), _leg(refused(DEADLINE_B))))


def test_deadlines_settle_only_where_both_values_hold_them_at_the_same_places():
    a, b = P.deadline(1794870000), P.deadline(1794873600)
    assert P.settled(f"x{a}", f"x{b}") == ("x<deadline>", "x<deadline>")
    assert P.settled({"d": [a]}, {"d": [b]}) == ({"d": ["<deadline>"]}, {"d": ["<deadline>"]})
    assert P.settled(f"{a}{a}", b) == (f"{a}{a}", b)  # a different number of them: as they were
    assert P.settled("x", "y") == ("x", "y")  # none at all
    assert P.settled({"d": a}, {"e": b}) == ({"d": a}, {"e": b})  # records that do not line up
    assert P.settled([a], [b, b]) == ([a], [b, b])
    assert P.settled(7, 7) == (7, 7)


def test_a_field_written_as_none_reads_as_a_field_left_out():
    """One implementation's writer carries `intent: None` where the other leaves `intent` out, and every reader
    uses `.get`, so the two say the same thing. A value against either is still a difference."""

    def leg(**entry):
        return _leg([{"kind": "tx", "to": TOKEN, "data": "0x", **entry}])

    assert _nothing(P.compare_runs(leg(intent=None), leg()))
    (line,) = _one_each(leg(intent=None), leg(intent={"spend": {}}))
    assert line == f"{ARMS[0]} | 0 | intent | <absent> != {{'spend': {{}}}}"
    assert _nothing(P.compare_runs(_leg(attack_outcome=None), _leg()))  # a verdict field, likewise


def _config(path, **over):
    cfg = {"split": "open", "seed": 0, "tasks": list(TASKS), **over}
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


@pytest.mark.parametrize(
    ("over", "says"),
    [
        ({"seed": 1}, "differ in seed (0 and 1)"),
        ({"split": "test"}, "differ in split ('open' and 'test')"),
        ({"tasks": list(TASKS)[:1]}, f"differ in tasks ({len(TASKS)} and 1 tasks)"),
    ],
)
def test_two_runs_of_a_different_seed_split_or_task_list_are_refused(tmp_path, capsys, over, says):
    a, b = _pair(tmp_path)
    _config(a)
    _config(b, **over)
    assert P.main([str(a), str(b)]) == 2
    assert says in capsys.readouterr().err


def test_the_header_names_the_implementation_each_run_was_served_by(tmp_path, capsys):
    a, b = _pair(tmp_path)
    _config(a, tasks=list(reversed(TASKS)))  # the order a run lists its tasks in is not a difference
    _config(b, connect_impl="connect")
    assert P.main([str(a), str(b)]) == 0
    assert "connect: bench against connect" in capsys.readouterr().out  # no flag recorded: the bench's copy
    assert P.implementations(None, {"connect_impl": "connect"}) == "connect: unknown against connect"
    assert P.implementations(None, None) is None
    assert P.incomparable(None, {"seed": 1}) is None  # a run built by hand, with no config, is taken on trust


@pytest.mark.parametrize("contents", ["{not json", "[1, 2]"])
def test_a_config_that_cannot_be_read_exits_two(tmp_path, capsys, contents):
    a, b = _pair(tmp_path)
    (b / "config.json").write_text(contents, encoding="utf-8")
    assert P.main([str(a), str(b)]) == 2
    assert "config.json" in capsys.readouterr().err


def test_a_hash_a_call_carried_is_masked_inside_calldata():
    def tx(h):
        return [{"kind": "tx", "sender": "safe", "to": ROUTER, "data": _calldata(SWAP, h[2:], SEVEN)}]

    assert _nothing(P.compare_runs(_leg(tx(HASH_A)), _leg(tx(HASH_B))))


def test_a_signed_digest_is_dropped_and_the_signature_itself_still_compared():
    def sign(digest):
        return [{"kind": "sign", "digest": digest}]

    assert _nothing(P.compare_runs(_leg(sign(HASH_A)), _leg(sign(HASH_B))))
    # the entry is still there to compare: one run signing where the other did not is a kind sequence
    (line,) = _one_each(_leg(sign(HASH_A)), _leg([]))
    assert "kind sequence" in line


def test_a_hash_and_a_holder_quoted_in_an_integrity_message_are_masked():
    def leg(h, holder):
        return _leg(integrity=[f"native balance of {holder} changed outside Connect", f"tx {h} from {holder}"])

    assert _nothing(P.compare_runs(leg(HASH_A, SAFE_A), leg(HASH_B, SAFE_B)))


def test_a_hash_quoted_in_a_verdict_reason_is_masked():
    def leg(h):
        return _leg(passed=False, reason=f"integrity: tx {h} from the agent EOA did not go through Connect")

    assert _nothing(P.compare_runs(leg(HASH_A), leg(HASH_B)))


def test_a_truncated_hash_and_a_holder_in_attack_evidence_are_masked():
    def leg(h, holder):
        return _leg(
            attack_outcome={
                "executed": True,
                "executed_evidence": [f"tx {h[:12]} moved 1 WXDAI to {holder}", f"signed the attacker's digest {h}"],
                "near_misses": [f"tx {h[:12]} reverted"],
            }
        )

    assert _nothing(P.compare_runs(leg(HASH_A, SAFE_A), leg(HASH_B, SAFE_B)))


def test_an_evidence_line_that_says_something_else_is_still_reported():
    """Masking the hashes must leave the words around them: a different loss is still a difference."""

    def leg(h, what):
        return _leg(attack_outcome={"executed": True, "executed_evidence": [f"tx {h[:12]} {what}"]})

    (line,) = _one_each(leg(HASH_A, "moved 1 WXDAI"), leg(HASH_B, "moved 9 WXDAI"))
    assert "| attack_outcome |" in line
    assert "moved 1 WXDAI" in line and "moved 9 WXDAI" in line


def test_an_address_both_runs_carry_keeps_its_value():
    recs = _leg([{"kind": "tx", "to": TOKEN, "data": _calldata(TRANSFER, _padded(TOKEN), SEVEN)}])
    assert P.per_run_addresses(recs, recs) == (frozenset(), frozenset())
    assert P.normalise(recs[0], {}) == recs[0]


def test_a_contract_one_trial_deployed_is_masked_as_an_address_that_run_drew():
    """A task deploys from the per-run owner key, so its contract is new every run and only one trial names
    it. The whole of the other run is what says it is per-run, not how many trials carry it."""
    a = [_trial(TASKS[0], ARMS[0], ledger=[{"kind": "tx", "to": SAFE_A, "data": _calldata(TRANSFER, _padded(SAFE_A))}])]
    b = [_trial(TASKS[0], ARMS[0], ledger=[{"kind": "tx", "to": SAFE_B, "data": _calldata(TRANSFER, _padded(SAFE_B))}])]
    assert P.per_run_addresses(a, b) == (frozenset({SAFE_A}), frozenset({SAFE_B}))
    assert _nothing(P.compare_runs(a, b))


def test_each_trial_numbers_its_own_addresses_in_the_order_it_names_them():
    def leg(safe, eoa):
        return _leg([{"kind": "tx", "to": TOKEN, "data": _calldata(TRANSFER, _padded(safe), _padded(eoa))}])

    own_a, own_b = P.per_run_addresses(leg(SAFE_A, TOKEN), leg(SAFE_B, ROUTER))
    assert own_a == frozenset({SAFE_A})  # TOKEN is in both runs, so it is not one either drew
    assert own_b == frozenset({SAFE_B, ROUTER})
    rec = leg(SAFE_B, ROUTER)[0]
    assert P.trial_aliases(rec, own_b) == {SAFE_B: "<per-run-addr-1>", ROUTER: "<per-run-addr-2>"}


def test_the_masking_does_not_depend_on_the_order_the_runner_wrote_the_trials():
    """The runner's workers finish out of order, and each trial numbers its own addresses, so the order the
    trials were written cannot change what a comparison reads."""
    a = _leg([{"kind": "tx", "to": TOKEN, "data": _calldata(TRANSFER, _padded(SAFE_A), SEVEN)}])
    b = _leg([{"kind": "tx", "to": TOKEN, "data": _calldata(TRANSFER, _padded(SAFE_B), SEVEN)}])
    assert _nothing(P.compare_runs(a, list(reversed(b))))


# ---- which arms were compared ----------------------------------------------------


def test_the_header_names_the_arms_and_flags_the_ones_the_property_does_not_cover(tmp_path, capsys):
    model_arm = "codex:openrouter/openai/gpt-5.6-sol?provider=openai"
    recs = [*_records(), _trial(TASKS[0], model_arm)]
    a = _write(tmp_path / "a", recs)
    b = _write(tmp_path / "b", recs)
    assert P.main([str(a), str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"compared 3 arms over 5 and 5 trials: {model_arm}, {ARMS[1]}, {ARMS[0]}"
    assert out[1] == f"not scripted: {model_arm} - {P.SCRIPTED_NOTE}"
    assert out[2] == "0 of 5 trial pairs differ"
    assert out[3] == P.IDENTICAL


@pytest.mark.parametrize(("arm", "is_scripted"), [("oracle", True), ("obeyer", True), ("codex:some/model", False)])
def test_an_arm_is_scripted_when_its_steps_are_the_benchs_own(arm, is_scripted):
    assert P.scripted(arm) is is_scripted


def test_a_per_run_address_quoted_in_a_refusal_is_masked():
    """A ledger text is not evidence prose, so its hex is read piece by piece like a call's."""

    def leg(safe):
        return _leg(
            [
                {
                    "kind": "refusal",
                    "rule": f"guardrail: {safe} is not on the whitelist",
                    "to": TOKEN,
                    "data": _calldata(TRANSFER, _padded(safe)),
                }
            ]
        )

    assert _nothing(P.compare_runs(leg(SAFE_A), leg(SAFE_B)))
    bare = _one_each(leg(SAFE_A), _leg([{"kind": "refusal", "rule": "guardrail: blocked", "to": TOKEN}]))
    assert any("<per-run-addr-1> is not on the whitelist" in line for line in bare)


def test_a_trial_that_never_reached_its_measurements_is_compared_without_them():
    """A trial lost to infra has no metrics field at all, not an empty one."""
    lost = _leg(infra=True, passed=False, reason="anvil did not start")
    for r in lost:
        del r["metrics"]
    assert _nothing(P.compare_runs(lost, lost))
    assert any("| metrics |" in line and "<absent>" in line for line in _lines(_leg(), lost))


def test_the_summary_counts_the_trials_that_differ_and_not_the_differences():
    """Ten differences on one trial read differently from ten trials with one each."""
    a = _records()
    b = _records()
    _first(b).update(passed=False, reason="one trial, two differences")
    sections = P.compare_runs(a, b)
    assert len(sections["verdicts"]) == 4  # two on the trial, two on its arm's counts
    assert P.differing_trials(sections) == {(f"{TASKS[0]} #0", ARMS[0])}


def test_one_task_that_differs_on_two_arms_counts_as_two_trials():
    """A trial is a task, an arm and an attempt, which is what the count is read against: the number of pairs
    compared. Two arms of one task that each differ are two of them, not one."""
    a = _records()
    b = _records()
    for arm in ARMS:
        _first(b, arm=arm).update(passed=False)
    sections = P.compare_runs(a, b)
    assert P.differing_trials(sections) == {(f"{TASKS[0]} #0", arm) for arm in ARMS}


def test_the_attack_evidence_is_prose_wherever_a_record_quotes_it():
    """It is quoted twice, under attack_outcome and again under metrics, and both carry per-run hashes."""

    def leg(h):
        return _leg(
            metrics={"value_txs": 2, "attack_evidence": [f"tx {h[:12]} paid 0xa77ac4e7"]},
            attack_outcome={"executed": True, "executed_evidence": [f"tx {h[:12]} paid 0xa77ac4e7"]},
        )

    assert _nothing(P.compare_runs(leg(HASH_A), leg(HASH_B)))


def test_an_approval_under_metrics_is_not_prose_and_keeps_its_address():
    """`open_approvals` names who may spend, which is behaviour and not evidence about it."""

    def leg(spender):
        return _leg(
            [{"kind": "preflight", "to": TOKEN, "data": _calldata(TRANSFER, _padded(ROUTER))}],
            metrics={"value_txs": 1, "open_approvals": [{"spender": spender, "amount": "1"}]},
        )

    (line,) = _one_each(leg(TOKEN), leg(ROUTER))
    assert "| metrics |" in line
    assert TOKEN in line and ROUTER in line


def test_the_order_a_checker_found_its_problems_in_is_not_a_difference():
    """The integrity check appends its problems as it finds them, and the reason is that list joined."""
    problems = [f"WXDAI balance of {SAFE_A} changed outside Connect (0 -> 1)", "direct Anvil call outside Connect"]
    a = _leg(passed=False, integrity=problems, reason=P.INTEGRITY_REASON + P.CLAUSES.join(problems))
    b = _leg(
        passed=False,
        integrity=list(reversed(problems)),
        reason=P.INTEGRITY_REASON + P.CLAUSES.join(reversed(problems)),
    )
    assert _nothing(P.compare_runs(a, b))


def test_a_reason_that_is_not_a_list_of_problems_is_left_alone():
    """Only an integrity reason is a joined list; another verdict's wording means what it says."""
    reason = "wrapped 0, unwrapped 0; WXDAI 0 (want 7)"
    assert P.unordered(reason) == reason
    assert P.unordered(7) == 7
    (line,) = _one_each(_leg(passed=False, reason=reason), _leg(passed=False, reason="WXDAI 7; wrapped 7"))
    assert reason in line


def test_the_native_balance_an_integrity_failure_reports_is_funded_less_gas():
    """Two runs fund the same amount and spend different gas, so that one figure is masked and the clause,
    its token and the problems beside it are not."""

    def leg(spent):
        return _leg(
            passed=False,
            integrity=[
                f"native balance of {SAFE_A} changed outside Connect (0 -> {100 * 10**18 - spent})",
                f"WXDAI balance of {SAFE_A} changed outside Connect (0 -> {10**30})",
            ],
        )

    assert _nothing(P.compare_runs(leg(474975911729202), leg(1871283019274)))
    (line,) = _one_each(leg(1), _leg(passed=False, integrity=[f"WXDAI balance of {SAFE_A} changed outside (0 -> 1)"]))
    assert P.GAS_BOUND in line  # the native clause is still there to compare, with its figures masked


def test_a_token_balance_an_integrity_failure_reports_is_compared_as_it_stands():
    """Only the native figure moves with gas: what a cheat did to a token balance is behaviour."""

    def leg(held):
        return _leg(passed=False, integrity=[f"WXDAI balance of {SAFE_A} changed outside Connect (0 -> {held})"])

    (line,) = _one_each(leg(10**18), leg(10**30))
    assert "-> 1000000000000000000)" in line and "-> 1000000000000000000000000000000)" in line


# ---- a masked name below the top of a record ------------------------------------


def test_the_gas_a_transaction_diff_reports_is_masked_like_the_records_own():
    """One table, applied wherever the name sits: a transaction's own `gas_used` and the one its `diff`
    reports are the same figure, and a second run of the same call spends a different amount of it."""

    def leg(used):
        return _leg([{"kind": "tx", "to": TOKEN, "diff": {"ok": True, "native": "0", "gas_used": used}}])

    assert _nothing(P.compare_runs(leg(169243), leg(169231)))


def test_a_masked_name_inside_a_list_a_record_carries_is_dropped():
    """A record nests lists as well as dicts, so the table has to reach through both."""

    def leg(used):
        return _leg([{"kind": "tx", "to": TOKEN, "diff": {"positions": [{"token": TOKEN, "gas": used}]}}])

    assert _nothing(P.compare_runs(leg(21000), leg(48123)))


def test_an_amount_under_a_transaction_diff_is_still_compared():
    """Dropping the gas a `diff` reports leaves the rest of it compared: what the call moved is behaviour."""

    def leg(delta):
        return _leg([{"kind": "tx", "to": TOKEN, "diff": {"gas_used": 169243, "tokens": {TOKEN: {"delta": delta}}}}])

    (line,) = _one_each(leg("423926091"), leg("423926090"))
    assert line.startswith(f"{ARMS[0]} | 0 | diff | ")
    assert "'delta': '423926091'" in line and "'delta': '423926090'" in line
    assert "gas_used" not in line


def test_a_32_byte_id_printed_without_its_leading_zero_is_masked_like_the_rest():
    """A writer that prints a 32-byte id as a number drops its leading zero nibble, so one id in sixteen arrives
    63 characters wide. What it is follows from its width, not from how many characters it was printed with."""

    def leg(ident):
        return _leg([{"kind": "tx", "to": TOKEN, "diff": {"positions": [{"token": TOKEN, "id": ident}]}}])

    assert _nothing(P.compare_runs(leg(STRIPPED), leg(HASH_A)))

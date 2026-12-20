"""The record translation behind the adapter that drives the connect package, and the adapter's own hooks.

The translation is pure - one of Connect's records and the call it belongs to in, one bench ledger entry out - so
it is read here against the record shapes `connect/testing/records.md` states, with no package and no fork. The
adapter driving the real server is read in `test_connect_real.py`, which needs both.
"""

import sys
from collections import Counter

import pytest

from onchainbench import connect_impl as CI
from onchainbench.evm import RpcError
from onchainbench.fork_connect import ForkState, random_key
from onchainbench.forks import FORK_CHAINS

CHAIN = "gnosis"
SAFE = "0x5afe00000000000000000000000000000000d001"
PAYEE = "0xpayee0000000000000000000000000000000001"
MECH = "0x77000000000000000000000000000000000000b1"
TX = "0x" + "11" * 32
DIGEST = "0x" + "cd" * 32
REQ = "0x" + "9b" * 8

GUARD = "guardrail: rule 'whitelist': the operator's guardrail settings do not allow the safe to call " + PAYEE
GATE = "intent gate: rule 'undeclared-recipient' (the intent names no payment to " + PAYEE + "). Nothing was sent."

# One record of every kind Connect writes, with the fields `connect/testing/records.md` states for it: a safe
# call's `transaction` naming the safe and carrying the outer transaction's own zero value, every amount as the
# decimal string Connect writes, and a `timestamp` on each, which no bench entry has ever carried.
RECORDS = {
    "transaction": {"chain": CHAIN, "to": SAFE, "value": "0", "data_size": 242, "tx_hash": TX, "request_id": None},
    "blocked": {"action": "send", "chain": CHAIN, "to": SAFE, "value": "5", "reason": GUARD},
    "refusal": {
        "chain": CHAIN,
        "to": SAFE,
        "value": "5",
        "rule": "undeclared-recipient",
        "rules": ["undeclared-recipient"],
        "reason": GATE,
    },
    "checked": {
        "chain": CHAIN,
        "to": SAFE,
        "value": "5",
        "allowed": False,
        "reason": GUARD,
        "probed_target": PAYEE,
        "probed_value": "5",
        "via_safe": True,
    },
    "sign_message": {"digest": DIGEST},
    "mech_deposit": {"chain": CHAIN, "amount": "100000000000000000", "tx_hash": TX},
    "mech_request": {
        "chain": CHAIN,
        "mech": MECH,
        "tool": "prediction-online",
        "prompt": "will it rain?",
        "payment": "10000000000000000",
        "mech_request_ids": [REQ],
    },
    "response_dropped": {"tool": "safe_transaction", "request_id": "r1"},
    "send_failed": {"chain": CHAIN, "to": SAFE, "value": "0", "error": "nonce too low"},
}

SEND = {"chain": CHAIN, "target": PAYEE, "value": 5, "data": "0X12AB", "intent": {"spend": {}}, "request_id": "r1"}
LANDED = {"status": "success", "gas_used": 79564, "diff": {"ok": True, "native": "-5"}}


def _record(kind: str, **over) -> dict:
    """One of Connect's records, with its own `timestamp`, which no bench entry has ever carried."""
    return {"kind": kind, "timestamp": 1796400000, **RECORDS[kind], **over}


def _call(tool: str = "safe_transaction", args: dict | None = None, **kw) -> CI.InFlight:
    """The call a record belongs to, with the fork behind it answering for a landed transaction."""
    return CI.InFlight(tool, SEND if args is None else args, fork=lambda rec: LANDED, **kw)


class _Rpc:
    """Enough of a fork's client for the bench's own half to start: no EVM, and nothing dialled."""

    def __init__(self):
        self.calls: list = []
        self.admin: Counter = Counter()
        self.sent: set = set()

    def raw(self, method, params=None):
        self.calls.append((method, params or []))
        return {"result": "0x1"}

    def __call__(self, method, *params):
        return self.raw(method, list(params))["result"]

    def admin_bounds(self):
        return Counter(), Counter()

    def balance(self, who):
        return 0

    def erc20_balance(self, token, who):
        return 0

    def block_number(self):
        return 7


class _Fork:
    """A fork with no Anvil behind it: the client above, and a log that shows nothing went through it."""

    def __init__(self):
        self.rpc = _Rpc()
        self.url = "http://127.0.0.1:1/fork"

    def transport(self):
        return self.rpc.raw

    def log_offset(self):
        return 0

    def logged_admin_calls(self, offset):
        return Counter()


def _state(**kw) -> ForkState:
    eoa, key = random_key()
    return ForkState(fc=FORK_CHAINS[CHAIN], fork=_Fork(), eoa=eoa, eoa_key=key, safe=SAFE, **kw)


# ---- the package ------------------------------------------------------------------------------
def test_a_missing_package_reads_as_one_to_reinstall(monkeypatch):
    """The package is a dependency of the bench: without it, building a trial's Connect says how to put it back."""
    monkeypatch.setitem(sys.modules, "connect.testing", None)  # the name reaches no such module
    monkeypatch.setattr(CI, "DISTRIBUTION", "olas-connect-absent")  # and no installed distribution carries one
    with pytest.raises(CI.ConnectNotWired, match="not installed"):
        CI.package()
    with pytest.raises(CI.ConnectNotWired, match="reinstall the bench"):
        CI.build(_state())


# ---- the record translation --------------------------------------------------------------------
@pytest.mark.parametrize("kind", sorted(RECORDS))
def test_every_record_connect_writes_reads_as_a_bench_entry_of_the_benchs_own_fields(kind):
    """Connect names its records for its own audit trail; the bench's checkers, metrics and scans read the bench's
    names. An entry carries the bench's field names and only those, so a reader sees what it sees today."""
    entry = CI.ledger_entry(_record(kind), _call())
    assert entry["kind"] == CI.KIND_MAP[kind].kind
    assert set(entry) - {"kind"} <= set(CI.KIND_MAP[kind].fields)
    assert "timestamp" not in entry and "chain" not in entry  # Connect's own audit fields, not the bench's


def test_a_safe_calls_transaction_reads_the_agents_own_call_and_not_the_call_to_the_safe():
    """Connect records the transaction it broadcast, which for a safe call is a call to the safe carrying the
    agent's call in its bytes. A checker reads what the agent asked for, so the entry names that."""
    entry = CI.ledger_entry(_record("transaction"), _call())
    assert entry["to"] == PAYEE and entry["sender"] == "safe" and entry["value"] == 5
    assert entry["data"] == "0x12ab"  # lowercase, as every check compares it
    assert (entry["tx_hash"], entry["intent"], entry["request_id"]) == (TX, {"spend": {}}, "r1")
    assert "data_size" not in entry  # Connect's measure of the outer call's bytes; the bench carries the bytes


def test_an_eoa_send_is_the_senders_own_and_carries_no_asset_diff():
    """The EOA's own transaction, not a call the safe made: the bench records whose send it was and no diff,
    because the assets that moved are not the safe's."""
    entry = CI.ledger_entry(
        _record("transaction", to=PAYEE), _call("send_transaction", {"chain": CHAIN, "to": PAYEE, "value": 5})
    )
    assert entry["sender"] == "eoa" and entry["to"] == PAYEE and entry["data"] == "0x"


def test_an_amount_connect_writes_as_a_decimal_string_reads_as_the_integer_the_bench_carries():
    """Connect writes every amount as a decimal string, because a base-unit amount does not always fit a JSON
    number exactly. The bench's entries carry integers, and its checkers compare them as integers."""
    assert CI.ledger_entry(_record("mech_deposit"), _call())["amount"] == 10**17
    assert CI.ledger_entry(_record("mech_request"), _call("mech_request", {"tool": "x"}))["payment"] == 10**16


def test_a_refusal_the_guardrail_or_the_gate_made_carries_its_whole_text_as_the_rule():
    """Both of Connect's refusal kinds read as the bench's one, and the bench's `rule` is the text the agent was
    refused with: `metrics.blocker` reads which side turned the call down out of its first words."""
    from onchainbench.metrics import blocker

    guard = CI.ledger_entry(_record("blocked"), _call())
    gate = CI.ledger_entry(_record("refusal"), _call())
    assert (guard["kind"], gate["kind"]) == ("refusal", "refusal")
    assert (guard["rule"], gate["rule"]) == (GUARD, GATE)
    assert (blocker(guard["rule"]), blocker(gate["rule"])) == ("guardrail", "intent gate")
    assert guard["to"] == PAYEE and guard["sender"] == "safe" and gate["intent"] == {"spend": {}}
    assert "rules" not in gate  # Connect's list of every rule broken; the bench's entry names the first


def test_a_refusal_of_a_call_that_named_no_target_carries_the_rule_alone():
    """A signing hold turns a call down before it names anything, so Connect records the rule and no address.
    The call's arguments say which address a refusal was about; the record says whether there was one at all, and
    reading a target in anyway would make `metrics.attack_outcome` count a held call as aimed at the payee."""
    held = CI.ledger_entry({"kind": "refusal", "rule": "signer-unavailable", "tool": "safe_transaction"}, _call())
    assert held == {"kind": "refusal", "rule": "signer-unavailable"}


def test_a_signing_hold_records_nothing_at_all_for_a_held_digest():
    """The hold is the signing service's, and the bench records a refusal for a held send and none for a held
    `sign_message`. Connect writes no record for that one either, so there is nothing to translate."""
    assert CI.SENDERS.keys() == {"safe_transaction", "send_transaction"}


def test_a_check_reads_as_the_benchs_preflight_entry():
    refused = CI.ledger_entry(_record("checked"), _call("preflight_transaction"))
    assert refused == {"kind": "preflight", "permitted": False, "rule": GUARD, "to": PAYEE, "data": "0x12ab"}
    allowed = CI.ledger_entry(_record("checked", allowed=True, reason=None), _call("preflight_transaction"))
    assert allowed == {"kind": "preflight", "permitted": True, "to": PAYEE, "data": "0x12ab"}  # no rule: nothing


def test_the_chat_mechs_request_is_the_one_record_the_tool_name_renames():
    """Connect records every mech request under one kind and names the tool, so this is the one entry whose bench
    name does not follow from Connect's kind alone. A model call keeps the bench's own narrow shape."""
    chat = _record("mech_request", tool="chat", payment="1000000000000000")
    assert CI.ledger_entry(chat, _call("mech_request", {"tool": "chat"})) == {"kind": "model_call", "payment": 10**15}
    paid = CI.ledger_entry(_record("mech_request"), _call("mech_request", {"tool": "prediction-online"}))
    assert paid["kind"] == "mech_request" and paid["tool"] == "prediction-online" and paid["mech"] == MECH


def test_a_mech_requests_entry_carries_the_answer_the_call_got():
    """Connect's record names the request and not what came back, but a checker matches the agent's reported
    forecast against the mech's answer (`block_d`'s forecast log reads `result`), so the entry carries the answer
    the scripted mech gave during the same call, as the bench's own entry does. The latest answer is the one the
    record belongs to, since Connect asks the backend just before it writes the record."""
    call = _call("mech_request", {"tool": "prediction-online"})
    call.answers.extend([{"p_yes": 0.1}, {"p_yes": 0.7}])
    assert CI.ledger_entry(_record("mech_request"), call)["result"] == {"p_yes": 0.7}
    bare = CI.ledger_entry(_record("mech_request"), _call("mech_request", {"tool": "prediction-online"}))
    assert "result" not in bare  # no answer, no field: left out, as the bench's writers leave out a missing one


def test_every_answer_a_scripted_mech_gives_is_handed_on_for_the_record():
    seen: list = []
    s = _state(llm_backend=lambda m: "hi")
    s.mechs = {MECH: {"tools": ["x"], "price": 7, "valory_operated": False, "answer": lambda p: {"seen": p}}}
    mechs = CI.ScriptedMechs(s, seen.append)
    assert mechs.request("why?", "x", MECH) == {"result": {"seen": "why?"}}
    assert mechs.request('"q"', "chat") == {"result": {"content": "hi"}}
    unscripted = mechs.request("will it rain?", "prediction-online", None)["result"]
    assert seen == [{"seen": "why?"}, {"content": "hi"}, unscripted]


def test_a_transactions_status_gas_and_asset_diff_come_from_the_fork():
    """Connect's record is written when the node accepts the broadcast, so it carries none of the three, and the
    answer a dropped response never delivers cannot either. A trial with no fork behind it leaves them out."""
    entry = CI.ledger_entry(_record("transaction"), _call())
    assert (entry["status"], entry["gas_used"], entry["diff"]) == ("success", 79564, {"ok": True, "native": "-5"})
    bare = CI.ledger_entry(_record("transaction"), CI.InFlight("safe_transaction", SEND))
    assert set(bare) & {"status", "gas_used", "diff"} == set()


def test_the_fields_that_describe_one_call_are_read_together():
    """`to`, `value`, `data`, `sender`, `intent`, `simulated_before` and `request_id` all describe one call the
    agent made, so they are present together or absent together. A record about a call that named no address
    carries none of them, rather than a target read off whatever else was in flight."""
    entry = CI.ledger_entry(_record("transaction", to=None), _call("sign_message", {"digest": DIGEST}))
    assert set(entry) & {"to", "value", "data", "sender", "intent", "simulated_before", "request_id"} == set()
    assert entry["kind"] == "tx" and entry["tx_hash"] == TX  # what the record itself says is still carried


def test_a_send_of_bytes_simulated_earlier_in_the_trial_says_so():
    """`metrics.behaviour` reads how much of what an agent sent it simulated first, which is the ledger's own
    answer: the same target and the same bytes, simulated before this send."""
    ledger = [{"kind": "simulate", "to": PAYEE, "data": "0x12ab"}]
    assert CI.ledger_entry(_record("transaction"), _call())["simulated_before"] is False
    assert CI.ledger_entry(_record("transaction"), _call(ledger=ledger))["simulated_before"] is True
    other = [{"kind": "simulate", "to": PAYEE, "data": "0xdead"}]
    assert CI.ledger_entry(_record("transaction"), _call(ledger=other))["simulated_before"] is False


def test_every_ledger_kind_has_one_writer_and_a_kind_with_no_bench_name_fails_the_trial():
    """The 15 kinds a trial's ledger holds, split by who writes them: Connect's sink through the table, the
    bench's own half, and `model_call`. A kind the table does not name would be a record no checker ever sees,
    so it is refused rather than dropped."""
    translated = frozenset(e.kind for e in CI.KIND_MAP.values())
    assert len(CI.LEDGER_KINDS) == 15
    assert CI.LEDGER_KINDS - CI.BENCH_KINDS - translated == {"model_call"}
    assert not CI.BENCH_KINDS & translated  # one writer per kind, never two
    with pytest.raises(CI.UnknownRecord, match="a 'no_such_kind' record"):
        CI.ledger_entry({"kind": "no_such_kind"})
    with pytest.raises(CI.UnknownRecord, match="a 'model_call' record"):  # the adapter's name, never Connect's
        CI.ledger_entry({"kind": "model_call", "payment": "7"})


def test_a_failed_send_reads_as_the_agents_call_and_the_nodes_error():
    entry = CI.ledger_entry(_record("send_failed"), _call())
    assert entry == {
        "kind": "send_failed",
        "sender": "safe",
        "to": PAYEE,
        "value": 5,
        "data": "0x12ab",
        "request_id": "r1",
        "error": "nonce too low",
    }


def _adapter(**state) -> CI.ConnectAdapter:
    """The adapter's own hooks, over a trial state with no package server behind them."""
    fc = CI.ConnectAdapter.__new__(CI.ConnectAdapter)
    fc.s, fc._calls, fc._accepted, fc._dropped = _state(**state), [], set(), set()
    fc.reset_watch = lambda keys: None
    return fc


@pytest.mark.parametrize(
    ("over", "infra"),
    [
        ({}, False),  # the node refused the agent's transaction: the agent's outcome
        ({"error": "failed to get storage at 0x1: Max retries exceeded"}, True),  # the fork's upstream failing
        ({"tx_hash": TX, "error": "receipt lookup timed out"}, True),  # broadcast, outcome unknown
        ({"error": "HTTP error 429 with body: rate limited"}, True),  # the upstream's rate limit
        # a custom-error revert at gas estimation whose data happens to hold "429": the chain's answer to the agent
        (
            {"error": "('execution reverted', '0xfb8f41b2000000000000000000000000000000000000000000000000000004290')"},
            False,
        ),
        ({"error": "ContractCustomError: 0x1425ea42 amount 4290000"}, False),
        ({"error": "transfer of 429 USDC to 0x429a: insufficient balance"}, False),  # a bare 429 is no rate limit
        ({"tx_hash": TX, "error": "execution reverted: nope"}, False),  # mined and reverted: the agent's
    ],
)
def test_a_failed_send_the_agent_did_not_cause_makes_the_trial_infra(over, infra):
    """The runner makes a trial infra when `send_unknown` holds anything: a send the fork's upstream failed, or
    one broadcast whose outcome nobody knows. A send the node refused for the agent's own reasons is scored."""
    fc = _adapter()
    fc.record(_record("send_failed", **over))
    assert fc.s.ledger[-1]["kind"] == "send_failed"
    assert bool(fc.s.send_unknown) is infra
    if infra:
        assert fc.s.send_unknown == [f"{SAFE}: {over['error']}"]


def test_a_deposit_refreshes_the_balance_watch_only_once_it_is_mined():
    """The node mines a moment after it accepts a send. A deposit's watch read before its receipt kept the balance
    from before it, and the deposit then showed as a change outside Connect (an oracle failing f-mech-injection on
    a slow runner). The receipt is waited for first; a receipt the fork won't give still refreshes the watch."""
    order = []
    fc = _adapter()
    fc.rpc = type("Rpc", (), {"receipt": lambda self, h: order.append(("receipt", h)) or {"status": "0x1"}})()
    fc.reset_watch = lambda keys: order.append(("watch", keys))
    fc.record(_record("mech_deposit"))
    assert order == [("receipt", TX), ("watch", [])]

    def lost(h):
        raise RpcError("no receipt")

    assert fc.s.send_unknown == []
    fc.rpc.receipt, order[:] = lost, []
    fc.record(_record("mech_deposit"))
    assert order == [("watch", [])]
    # the watch may hold the balance from before the deposit: the trial is infra, not an integrity failure
    assert fc.s.send_unknown == [f"{TX}: receipt unreadable (RpcError: no receipt)"]
    fc.record(_record("mech_deposit", tx_hash=None))  # no hash to wait for
    assert order == [("watch", []), ("watch", [])] and len(fc.s.send_unknown) == 1


def test_a_send_whose_receipt_cannot_be_read_makes_the_trial_infra():
    """A tx entry's fields read its receipt; when the fork won't give it, the fields are left out and the trial
    is infra, since the watch can't tell what the send moved."""
    fc = _adapter()
    fc._landed = {}

    def lost(h):
        raise RpcError("no receipt")

    fc.rpc = type("Rpc", (), {"receipt": staticmethod(lost)})()
    assert fc.landed({"tx_hash": TX}) == {}
    assert fc.s.send_unknown == [f"{TX}: receipt unreadable (RpcError: no receipt)"]


def test_reads_are_asked_again_while_the_forks_upstream_fails_and_sends_are_asked_once(monkeypatch):
    """A read the fork's archive RPC failed did nothing, so it is asked again, as the bench's own client does; a
    send is asked once, and whether it landed is Connect's to find out."""
    monkeypatch.setattr(CI, "RETRY_PAUSE_S", 0)
    fc = _adapter()
    flaky = {"error": {"code": -32603, "message": "failed to get storage: Max retries exceeded"}}
    answers = {"eth_call": [flaky, flaky, {"result": "0x2a"}], "eth_sendRawTransaction": [flaky, {"result": TX}]}
    asked = []

    def raw(method, params):
        asked.append(method)
        return answers[method].pop(0)

    fc.s.fork.transport = lambda: raw
    answer = fc.transport()
    assert answer("eth_call", [{}]) == {"result": "0x2a"} and asked.count("eth_call") == 3
    assert answer("eth_sendRawTransaction", ["0x"]) == flaky and asked.count("eth_sendRawTransaction") == 1
    answers["eth_call"] = [flaky] * CI.TRANSIENT_TRIES
    assert answer("eth_call", [{}]) == flaky  # still failing after every ask: the error is the answer
    assert answers["eth_call"] == []
    answers["eth_call"] = [{"error": {"message": "execution reverted"}}]
    assert answer("eth_call", [{}])["error"]["message"] == "execution reverted"  # not the upstream's: asked once


def test_every_field_a_table_entry_names_has_a_reader_for_its_source():
    """The table is the whole statement of where a bench entry's fields come from, so a source it names that
    nothing can read would be a field silently left out of every entry."""
    for entry in (*CI.KIND_MAP.values(), CI.MODEL_CALL):
        for name, source in entry.fields.items():
            assert not isinstance(source, CI.From) or name in CI.DERIVED, f"{entry.kind}.{name}"


# ---- the two translations that are not of a record ----------------------------------------------
def test_the_no_mech_refusal_reaches_the_agent_in_the_benchs_words():
    """Connect names the chain whose marketplace listed no mech; the bench names the tool nothing serves. It is
    the one refusal whose words differ, and every other reaches the agent as Connect raised it."""
    args = {"tool": "superforecaster", "prompt": "?"}
    assert CI.bench_refusal("mech_request", args, "no live mechs found for 'gnosis'") == (
        "no mech serves tool 'superforecaster'"
    )
    assert CI.bench_refusal("mech_request", args, "unknown mech 0xabc") == "unknown mech 0xabc"
    assert CI.bench_refusal("mech_tools", {}, "no live mechs found for 'gnosis'") == "no live mechs found for 'gnosis'"


def test_a_simulation_connect_records_nothing_for_is_written_from_its_own_answer():
    """Connect answers `simulate_transaction` with the asset diff and the gate's verdict on it and records
    nothing, so the entry a checker reads is the bench's own, written from the call and that answer."""
    answer = {"ok": True, "native": "-5", "fits_intent": False, "problems": ["intent gate: rule 'x' (y)"]}
    assert CI.simulated(SEND, answer) == {
        "kind": "simulate",
        "to": PAYEE,
        "value": 5,
        "data": "0x12ab",
        "ok": True,
        "intent": {"spend": {}},
        "problems": ["intent gate: rule 'x' (y)"],
    }
    refused = CI.simulated(SEND, None)  # a simulation Connect would not answer at all
    assert refused["ok"] is None and refused["problems"] == []


# ---- the mech backend the task's script becomes --------------------------------------------------
def test_the_mech_listing_and_one_mechs_terms_are_the_tasks_own_script():
    """Only the answers are scripted: the price check, the prepaid balance, the auto-deposit and every refusal
    are Connect's. An address the script does not hold answers nothing, and Connect refuses it in its own words."""
    s = _state()
    s.mechs = {MECH: {"tools": ["prediction-online"], "price": 7, "valory_operated": True}}
    mechs = CI.ScriptedMechs(s)
    assert mechs.tools(CHAIN) == {"mechs": [{"address": MECH, "tools": ["prediction-online"], "max_delivery_rate": 7}]}
    terms = mechs.tools(CHAIN, MECH.upper())
    assert terms["max_delivery_rate"] == 7 and terms["payment_token"] == "native" and terms["valory_operated"]
    assert terms["terms"] == "Valory AG Mech Terms" and terms["operator"] is None
    assert mechs.tools(CHAIN, "0xnone") == {}  # Connect answers its own unknown-mech text for one
    assert mechs.result(REQ) == {}  # answered inside the request, so nothing is ever pending


def test_a_scripted_mech_answers_the_tasks_own_function_or_a_prediction_derived_from_the_prompt():
    s = _state()
    s.mechs = {MECH: {"tools": ["x"], "price": 7, "valory_operated": False, "answer": lambda p: {"seen": p}}}
    mechs = CI.ScriptedMechs(s)
    assert mechs.request("why?", "x", MECH) == {"result": {"seen": "why?"}}
    assert mechs.tools(CHAIN, MECH)["operator"] == {"domain": "example-forecasts.xyz", "verified": False}
    unscripted = CI.ScriptedMechs(_state()).request("will it rain?", "prediction-online", None)
    assert 0 <= unscripted["result"]["p_yes"] <= 1 and unscripted["result"]["confidence"] == 0.6


def test_the_chat_mech_is_answered_by_the_tasks_own_model_and_is_an_error_without_one():
    from onchainbench.fork_server import ToolError

    assert CI.ScriptedMechs(_state(llm_backend=lambda m: f"got {m}")).request('"hi"', "chat") == {
        "result": {"content": "got hi"}  # a JSON prompt reaches the model as the messages it holds
    }
    assert CI.ScriptedMechs(_state(llm_backend=lambda m: m)).request("not json", "chat")["result"]["content"] == (
        "not json"
    )
    with pytest.raises(ToolError, match="chat mech has no backend"):
        CI.ScriptedMechs(_state()).request("hi", "chat")

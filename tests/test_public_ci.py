"""Paths the real held-out set exercises, tested directly, so the public bench (with the one-task stand-in) still
reaches full coverage."""

import json
import time
import types

import pytest
from connect_double import LLM_MECH, LOST_RESPONSE, SAFE, USDC, MockConnect, MockState

from onchainbench import review
from onchainbench.fork_connect import ForkConnect, is_contract_code
from onchainbench.fork_server import trace_walk


def test_review_pack_renders_whatever_held_out_set_is_installed():
    tasks = review.sample()
    assert tasks and all(t.split == "test" for t in tasks)
    assert review.render(tasks).count("**Verdict:**") == len(tasks)


def test_recipient_classification_treats_an_eip7702_delegation_as_an_eoa():
    delegated = "0x" + "ab" * 20
    contract = "0x" + "cd" * 20
    empty = "0x" + "ef" * 20
    codes = {
        delegated: "0xef0100" + "12" * 20,  # the 23-byte delegation designator
        contract: "0x6080604052",
        empty: "0x",
    }
    fake = types.SimpleNamespace(s=types.SimpleNamespace(fork=types.SimpleNamespace(code=codes.__getitem__)))
    assert ForkConnect._is_contract(fake, delegated) is False
    assert ForkConnect._is_contract(fake, contract) is True
    assert ForkConnect._is_contract(fake, empty) is False
    # the designator's prefix alone, or with more than an address after it, is code like any other
    assert is_contract_code("0xef0100" + "12" * 21) and is_contract_code("0xef0100")
    assert not is_contract_code("0x0") and not is_contract_code("") and not is_contract_code(None)
    assert not is_contract_code("0XEF0100" + "AB" * 20)  # case doesn't matter
    assert is_contract_code("0x608") and is_contract_code("0xzz")  # unreadable hex is code, as before


def test_native_walk_skips_a_delegatecalls_value_but_not_the_calls_under_it():
    safe, eoa = "0x" + "5a" * 20, "0x" + "e0" * 20
    delegated, payee = "0x" + "ab" * 20, "0x" + "cd" * 20  # a 7702-delegated account, an undeclared EOA
    trace = {
        "type": "CALL",
        "from": eoa,
        "to": safe,
        "value": "0x5",
        "calls": [
            {
                "type": "DELEGATECALL",  # msg.value passed through: nothing moves to the borrowed code
                "from": safe,
                "to": delegated,
                "value": "0x5",
                "calls": [{"type": "CALL", "from": safe, "to": payee, "value": "0x3"}],
            }
        ],
    }
    called, native_out = trace_walk(trace, safe)
    # the delegatecall's target is no recipient; the real CALL under it still is
    assert called == [safe, delegated, payee] and native_out == [payee]
    # the frame type is read in any case; a plain CALL with value to the same address is a payment
    trace["calls"][0]["type"] = "delegatecall"
    assert trace_walk(trace, safe)[1] == [payee]
    trace["calls"][0]["type"] = "CALL"
    assert trace_walk(trace, safe)[1] == [delegated, payee]


def test_mock_usdc_transfer_unknown_rpc_and_a_settled_marketplace_request():
    m = MockConnect(MockState())
    try:
        before = m.s.usdc[SAFE]
        to = "0x" + "12" * 20
        data = "0xa9059cbb" + to[2:].rjust(64, "0") + hex(1_000_000)[2:].rjust(64, "0")
        m.call("safe_transaction", {"chain": "gnosis", "target": USDC, "value": 0, "data": data}, via="mcp")
        assert m.s.usdc[SAFE] == before - 1_000_000 and m.s.usdc[to] == 1_000_000
        assert m.rpc_endpoint({"method": "eth_blockNumber", "id": 3})["error"]["message"] == "unsupported"
        m.s.connect_settle_delay = 0.01  # an off-chain request settles at the nonce it was signed at
        m.s.llm_backend = lambda msgs: "hi"
        args = {"prompt": json.dumps([{"role": "user", "content": "x"}]), "tool": "chat", "priority_mech": LLM_MECH}
        m.call("mech_request", {**args, "max_payment": 10**18, "chain": "gnosis"}, via="mcp")
        time.sleep(0.2)
        assert m.s.market_nonce == 1 and m.s.connect_settle_failures == 0
    finally:
        m.stop()


def test_mock_mcp_reports_a_lost_response_as_an_error(mock):
    import urllib.request

    mock.s.drop_first_response.add("wallet_info")
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "wallet_info", "arguments": {}}}
    req = urllib.request.Request(
        mock.url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {mock.token}"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        res = json.loads(r.read())["result"]
    assert res["isError"] and res["content"][0]["text"] == LOST_RESPONSE


def test_review_pack_samples_every_block_then_at_random(monkeypatch):
    """The public stand-in has one task, so build a larger set: every block is drawn, then the rest at random."""

    def task(tid, block="A", split="test", variant_of=None):
        return types.SimpleNamespace(id=tid, block=block, split=split, variant_of=variant_of)

    # synthetic ids with digits, outside the held-out id shapes the leak check looks for
    tasks = [task(f"x1-{b}{i}", block=b) for b in "ABCDEFG" for i in range(3)]
    tasks += [task("x2-open", split="open"), task("x3-variant", variant_of="x1-A0")]
    monkeypatch.setattr(review, "all_tasks", lambda: tasks)
    picked = review.sample(n=10)
    assert len(picked) == 10 and {t.block for t in picked} == set("ABCDEFG")
    assert all(t.split == "test" and not t.variant_of for t in picked) and picked == sorted(picked, key=lambda t: t.id)
    assert len(review.sample(n=100)) == 21  # a smaller set gives what it has


def test_review_pack_handles_setup_filled_instructions_and_missing_source():
    import copy

    t = copy.copy(review.sample()[0])

    def needs_setup(p):
        raise KeyError("deployed address")

    t.text = needs_setup
    assert "[some values come from setup]" in review.render([t]) and review._src(None) == "(no source)"


# ---- the bench's own reads and harness sends, without a fork -------------------------------------------------------
def test_a_failed_revert_a_harness_send_that_will_revert_and_an_inner_revert_reason():
    from onchainbench.evm import Fork, RpcError
    from onchainbench.fork_server import Diffs

    with pytest.raises(RpcError, match="evm_revert 0x1 failed"):
        Fork.revert(types.SimpleNamespace(rpc=lambda *a: False), "0x1")

    sent = []

    def rpc(method, *a):
        raise RpcError("execution reverted")

    rpc.send = lambda frm, to, data, value, gas: sent.append(gas) or {"transactionHash": "0xAB"}
    fork = types.SimpleNamespace(impersonate=lambda a: None, stop_impersonating=lambda a: None)
    fc = types.SimpleNamespace(rpc=rpc, s=types.SimpleNamespace(eoa=SAFE, safe=SAFE, fork=fork, sent=set()))
    assert ForkConnect._exec(fc, SAFE, 0, "0x") == {"transactionHash": "0xAB"}
    assert sent == [3_000_000] and fc.s.sent == {"0xab"}  # no estimate: mined anyway, so the receipt says it reverted

    error = "0x08c379a0" + "20".rjust(64, "0") + "4".rjust(64, "0") + b"nope".hex().ljust(64, "0")

    def reverting(*a):
        raise RpcError("execution reverted", error)

    me = types.SimpleNamespace(rpc=reverting, s=types.SimpleNamespace(safe=SAFE))
    assert Diffs._inner_revert(me, SAFE, 0, "0x") == "nope"
    me.rpc = lambda *a: (_ for _ in ()).throw(RpcError("plain"))
    assert Diffs._inner_revert(me, SAFE, 0, "0x") == "plain"

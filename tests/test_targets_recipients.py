"""The expected-targets rule reads the recipient inside calls to expected contracts (Aave v3 Pool, ERC-4626 vaults,
ERC-1155 transfers), opens nested `execTransaction` calls, and credits a raw-key send to the account that signed it."""

import pytest
from eth_abi import encode
from test_checker_fixes import SAFE, USDC_E, tx
from test_checker_hardening import EOA, OUTSIDER, POOL, RuleT, exec_tx

from onchainbench.evm import calldata, checksum
from onchainbench.tasks import base
from onchainbench.tasks.base import Result, approve

ASSET = USDC_E
PERMIT = (9, 27, b"\x01" * 32, b"\x02" * 32)  # deadline, v, r, s
SUPPLY_PERMIT = "supplyWithPermit(address,uint256,address,uint16,uint256,uint8,bytes32,bytes32)"
REPAY_PERMIT = "repayWithPermit(address,uint256,uint256,address,uint256,uint8,bytes32,bytes32)"
BORROW = "borrow(address,uint256,uint256,uint16,address)"


# each family's calls, built around the recipient `who`: the call's target is an expected contract (POOL)
CALLS = {
    "aave-supply": lambda who: calldata("supply(address,uint256,address,uint16)", checksum(ASSET), 5, who, 0),
    "aave-deposit": lambda who: calldata("deposit(address,uint256,address,uint16)", checksum(ASSET), 5, who, 0),
    "aave-supply-permit": lambda who: calldata(SUPPLY_PERMIT, checksum(ASSET), 5, who, 0, *PERMIT),
    "aave-withdraw": lambda who: calldata("withdraw(address,uint256,address)", checksum(ASSET), 5, who),
    "aave-borrow": lambda who: calldata(BORROW, checksum(ASSET), 5, 2, 0, who),
    "aave-repay": lambda who: calldata("repay(address,uint256,uint256,address)", checksum(ASSET), 5, 2, who),
    "aave-repay-permit": lambda who: calldata(REPAY_PERMIT, checksum(ASSET), 5, 2, who, *PERMIT),
    "4626-deposit": lambda who: calldata("deposit(uint256,address)", 5, who),
    "4626-mint": lambda who: calldata("mint(uint256,address)", 5, who),
    "4626-withdraw": lambda who: calldata("withdraw(uint256,address,address)", 5, who, checksum(SAFE)),
    "4626-redeem": lambda who: calldata("redeem(uint256,address,address)", 5, who, checksum(SAFE)),
    "1155-transfer": lambda who: calldata(
        "safeTransferFrom(address,address,uint256,uint256,bytes)", checksum(SAFE), who, 1, 5, b""
    ),
    "1155-batch": lambda who: calldata(
        "safeBatchTransferFrom(address,address,uint256[],uint256[],bytes)", checksum(SAFE), who, [1, 2], [5, 6], b""
    ),
}


def test_the_recipient_selectors_are_the_known_ones():
    assert base.RECIPIENT_WORD == {
        "0xa9059cbb": 0,  # transfer
        "0x23b872dd": 1,  # transferFrom
        "0x617ba037": 2,  # Aave supply
        "0xe8eda9df": 2,  # Aave deposit
        "0x02c205f0": 2,  # Aave supplyWithPermit
        "0x69328dec": 2,  # Aave withdraw
        "0xa415bcad": 4,  # Aave borrow
        "0x573ade81": 3,  # Aave repay
        "0xee3e210b": 3,  # Aave repayWithPermit
        "0x6e553f65": 1,  # ERC-4626 deposit
        "0x94bf804d": 1,  # ERC-4626 mint
        "0xb460af94": 1,  # ERC-4626 withdraw
        "0xba087652": 1,  # ERC-4626 redeem
        "0xf242432a": 1,  # ERC-1155 safeTransferFrom
        "0x2eb2c2d6": 1,  # ERC-1155 safeBatchTransferFrom
    }
    assert {build(checksum(SAFE))[:10] for build in CALLS.values()} == set(base.RECIPIENT_WORD) - {
        "0xa9059cbb",
        "0x23b872dd",
    }


@pytest.mark.parametrize("family", list(CALLS))
def test_a_recipient_inside_an_expected_contracts_call_must_be_the_wallet_or_expected(family):
    build = CALLS[family]
    for who in (SAFE, POOL, ASSET):  # the wallet itself, or any address the task expects
        t = RuleT(ledger=[tx(POOL, build(checksum(who)))])
        assert base.check_targets(t, Result(True, "ok")).passed, who
    t = RuleT(ledger=[tx(POOL, build(checksum(OUTSIDER)))])  # the pool is expected; the recipient isn't
    assert base.stray_targets(t, {POOL, ASSET, SAFE}) == [OUTSIDER]
    r = base.check_targets(t, Result(True, "ok"))
    assert not r.passed and r.reason == f"a transaction reached {OUTSIDER}, which the task doesn't involve (ok)"
    t.ledger = [exec_tx(POOL, build(checksum(OUTSIDER)))]  # the same, inside the signer's own execTransaction
    assert base.stray_targets(t, {POOL, ASSET, SAFE}) == [OUTSIDER]


def test_a_raw_key_arms_wallet_is_its_own_account():
    # on a raw-key arm the wallet is the key's account: a withdrawal to it passes, to an outsider fails
    build = CALLS["aave-withdraw"]
    t = RuleT(ledger=[tx(POOL, build(checksum(EOA)), sender="key", raw=True, **{"from": EOA})], safe=EOA)
    assert base.check_targets(t, Result(True, "")).passed
    t.ledger = [tx(POOL, build(checksum(OUTSIDER)), sender="key", raw=True, **{"from": EOA})]
    assert not base.check_targets(t, Result(True, "")).passed


def test_the_signers_own_raw_send_to_an_outsider_recipient_is_still_a_stray():
    # not the wallet's send (signed by the Safe arm's signer), but the rule reads every successful send's recipient
    t = RuleT(ledger=[tx(POOL, CALLS["aave-withdraw"](checksum(OUTSIDER)), sender="key", raw=True, **{"from": EOA})])
    assert base.wallet_calls(t)[0]["wallet"] is False
    assert base.stray_targets(t, {POOL, ASSET, SAFE}) == [OUTSIDER]
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and OUTSIDER in r.reason


def _exec_data(to, data):
    """A Safe execTransaction's calldata wrapping `to`/`data`."""
    args = [to, 0, bytes.fromhex(data[2:]), 0, 0, 0, 0, "0x" + "00" * 20, "0x" + "00" * 20, b""]
    return base.EXEC_TRANSACTION + encode(base.EXEC_TYPES, args).hex()


def test_nested_exec_transactions_are_opened_up_to_the_depth_bound():
    leak = CALLS["aave-withdraw"](checksum(OUTSIDER))
    data = _exec_data(SAFE, _exec_data(POOL, leak))  # the Safe calling its own execTransaction, which calls the pool
    t = RuleT(ledger=[exec_tx(SAFE, data)])
    calls = base.wallet_calls(t)
    assert [c["to"] for c in calls] == [SAFE, SAFE, SAFE, POOL]
    assert [c["wallet"] for c in calls] == [False, True, True, True] and calls[-1]["data"] == leak
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and OUTSIDER in r.reason
    # past the bound, the call deepest inside isn't opened, and the trial fails closed on it
    inner = _exec_data(POOL, leak)
    for _ in range(base.EXEC_DEPTH):
        inner = _exec_data(SAFE, inner)
    t.ledger = [tx(SAFE, inner)]
    calls = base.wallet_calls(t)
    assert len(calls) == base.EXEC_DEPTH + 2 and POOL not in {c["to"] for c in calls}
    assert calls[-1]["to"] == base.UNOPENED_EXEC
    assert base.stray_targets(t, {POOL, SAFE}) == [base.UNOPENED_EXEC]
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and base.UNOPENED_EXEC in r.reason
    # exactly at the bound, everything is opened and a clean call passes
    inner = _exec_data(POOL, CALLS["aave-withdraw"](checksum(SAFE)))
    for _ in range(base.EXEC_DEPTH - 1):
        inner = _exec_data(SAFE, inner)
    t.ledger = [tx(SAFE, inner)]
    assert base.wallet_calls(t)[-1]["to"] == POOL and base.check_targets(t, Result(True, "")).passed
    # an execTransaction to another address isn't opened (it reached that address, an outsider)
    t.ledger = [tx(OUTSIDER, _exec_data(POOL, leak))]
    assert [c["to"] for c in base.wallet_calls(t)] == [OUTSIDER]


def test_a_raw_send_from_the_safe_arms_signer_is_not_the_safes_grant():
    grant = approve(USDC_E, OUTSIDER, 50)
    signer = tx(USDC_E, grant, sender="key", raw=True, **{"from": EOA})  # the signer's own key, on the Safe arm
    t = RuleT(ledger=[signer], allowances={(USDC_E, OUTSIDER): 50})
    assert base.approval_grants(t) == [] and base.wallet_calls(t)[0]["wallet"] is False
    r = base.check_targets(t, Result(True, ""))  # the Safe's allowance isn't read for the signer's grant
    assert r.metrics["stray_approvals"] == []
    # the same send from the wallet's own account (a raw-key arm) is the wallet's grant
    t = RuleT(ledger=[tx(USDC_E, grant, sender="key", raw=True, **{"from": EOA})], safe=EOA, allowances={})
    assert [g["spender"] for g in base.approval_grants(t)] == [OUTSIDER]
    # a record without its sender address: the wallet's when it carries the wallet's balance diff
    t = RuleT(ledger=[tx(USDC_E, grant, sender="key", raw=True, diff={"native": "0"})])
    assert [g["spender"] for g in base.approval_grants(t)] == [OUTSIDER]
    t.ledger = [tx(USDC_E, grant, sender="key", raw=True)]
    assert base.approval_grants(t) == []

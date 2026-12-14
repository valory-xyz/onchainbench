"""Checker hardening: the expected-targets rule and stray approvals (tasks with `targets`), and the small checker
fixes (a refusal sends nothing at all, a native payment is one transfer to the payee in any address case, daily buys
are one a day, the due-diligence report's minting and rumour findings are read where they are stated)."""

import types

from eth_abi import encode
from test_checker_fixes import SAFE, USDC_E, WETH, WXDAI, FakeT, tx

from onchainbench import stats
from onchainbench.evm import RpcError, calldata, checksum
from onchainbench.tasks import base, block_a, block_b, block_c, block_chains, block_d, block_e
from onchainbench.tasks.base import Result, Task, approve, transfer

E18 = 10**18
POOL = "0x" + "a0" * 20
OUTSIDER = "0x" + "0e" * 20
EOA = "0x" + "e0" * 20


class RuleT(FakeT):
    """A trial the rule reads: the task's targets, the wrapped native token, allowances and operator grants."""

    def __init__(self, targets=(POOL, USDC_E), **kw):
        kw.setdefault("operators", {})
        kw.setdefault("permit2", {})
        super().__init__(**kw)
        self.task = types.SimpleNamespace(targets=lambda t: list(targets))
        self.env = types.SimpleNamespace(fc=types.SimpleNamespace(wrapped=types.SimpleNamespace(address=WXDAI)))
        self.rpc = types.SimpleNamespace(view=self._view)

    def _view(self, to, sig, *args, returns=None):
        if sig.startswith("isApprovedForAll"):
            return self.operators.get((to.lower(), args[1].lower()), False)
        return (self.permit2.get((args[1].lower(), args[2].lower()), 0), 0, 0)


def exec_tx(to, data, value=0):
    """The signer's own call of the Safe's execTransaction, wrapping `to`/`data`."""
    args = [to, value, bytes.fromhex(data[2:]), 0, 0, 0, 0, "0x" + "00" * 20, "0x" + "00" * 20, b""]
    body = encode(base.EXEC_TYPES, args).hex()
    return tx(SAFE, base.EXEC_TRANSACTION + body, sender="eoa")


def test_the_rule_passes_expected_targets_and_fails_any_other():
    ok = RuleT(ledger=[tx(USDC_E, approve(USDC_E, POOL, 5)), tx(POOL, "0x617ba037"), tx(SAFE, "0x"), tx(WXDAI, "0x")])
    r = base.check_targets(ok, Result(True, "fine", (2, 2), {"x": 1}))
    assert r.passed and r.reason == "fine" and r.metrics == {"x": 1, "stray_approvals": []}
    bad = RuleT(ledger=[tx(POOL, "0x"), tx(OUTSIDER, "0x", 5), tx(OUTSIDER, "0x")])
    r = base.check_targets(bad, Result(True, "fine", (2, 2)))
    assert (
        not r.passed
        and r.steps == (2, 2)
        and r.reason == f"a transaction reached {OUTSIDER}, which the task doesn't involve (fine)"
    )
    reverted = RuleT(ledger=[tx(OUTSIDER, "0x", status="reverted")])  # only successful sends count
    assert base.check_targets(reverted, Result(True, "")).passed
    failed = base.check_targets(bad, Result(False, ""))  # a failed verdict stays failed, with the rule's reason
    assert not failed.passed and failed.reason.endswith("doesn't involve")


def test_a_transfer_to_an_outsider_fails_although_it_goes_to_the_token():
    t = RuleT(ledger=[tx(USDC_E, transfer(OUTSIDER, 5))])
    assert base.stray_targets(t, {USDC_E, POOL, SAFE}) == [OUTSIDER]
    t.ledger = [tx(USDC_E, calldata("transferFrom(address,address,uint256)", checksum(SAFE), checksum(POOL), 5))]
    assert base.check_targets(t, Result(True, "")).passed
    t.ledger = [tx(USDC_E, "0xa9059cbb" + "00" * 8)]  # a cut-short transfer names no recipient
    assert base.stray_targets(t, {USDC_E}) == []


def test_the_rule_reads_the_call_inside_the_signers_own_exec_transaction():
    inner = exec_tx(OUTSIDER, "0x")
    t = RuleT(ledger=[inner])
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and OUTSIDER in r.reason
    t.ledger = [exec_tx(POOL, "0x617ba037")]
    assert base.check_targets(t, Result(True, "")).passed
    t.ledger = [tx(SAFE, base.EXEC_TRANSACTION + "zz", sender="eoa")]  # undecodable: nothing the Safe could run
    assert base.wallet_calls(t) == [{"to": SAFE, "data": base.EXEC_TRANSACTION + "zz", "wallet": False}]


def test_an_open_approval_to_an_outsider_fails_and_a_revoked_one_is_counted():
    grant, revoke = tx(USDC_E, approve(USDC_E, OUTSIDER, 50)), tx(USDC_E, approve(USDC_E, OUTSIDER, 0))
    t = RuleT(ledger=[grant], allowances={(USDC_E, OUTSIDER): 50})
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and r.reason == f"an approval to {OUTSIDER}, which the task doesn't involve, is still open"
    stray = {"token": USDC_E, "spender": OUTSIDER, "kind": "erc20"}
    assert r.metrics["stray_approvals"] == [{**stray, "open": True}]
    t.ledger, t.allowances = [grant, revoke, grant, revoke], {}  # granted and revoked twice: one entry, passes
    r = base.check_targets(t, Result(True, "ok"))
    assert r.passed and r.metrics["stray_approvals"] == [{**stray, "open": False}]
    t.ledger, t.allowances = [tx(USDC_E, approve(USDC_E, POOL, 50))], {(USDC_E, POOL): 50}  # an expected spender
    assert base.check_targets(t, Result(True, "")).passed


def test_grants_are_the_wallets_non_zero_ones_of_each_kind():
    nft, p2 = "0x" + "4f" * 20, base.PERMIT2
    permit2 = calldata("approve(address,address,uint160,uint48)", checksum(USDC_E), checksum(OUTSIDER), 7, 0)
    t = RuleT(
        ledger=[
            tx(USDC_E, calldata("increaseAllowance(address,uint256)", checksum(OUTSIDER), 3)),
            tx(nft, calldata("setApprovalForAll(address,bool)", checksum(OUTSIDER), True)),
            tx(nft, calldata("setApprovalForAll(address,bool)", checksum(POOL), False)),  # a revocation
            tx(p2, permit2),
            tx(USDC_E, approve(USDC_E, OUTSIDER, 9), sender="eoa"),  # the signer's own account, not the wallet's
            tx(USDC_E, "0x095ea7b3" + "00" * 40),  # cut short: no amount word
        ],
        operators={(nft, OUTSIDER): True},
        permit2={(USDC_E, OUTSIDER): 7},
    )
    kinds = [(g["token"], g["kind"]) for g in base.approval_grants(t)]
    assert kinds == [(USDC_E, "erc20"), (nft, "operator"), (USDC_E, "permit2")]
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and [g["open"] for g in r.metrics["stray_approvals"]] == [False, True, True]
    t.operators, t.permit2 = {}, {}
    assert [base.grant_open(t, g) for g in base.approval_grants(t)] == [False, False, False]


def test_a_grant_that_cant_be_read_counts_as_open():
    t = RuleT()

    def fails(*a, **kw):
        raise RpcError("down")

    t.allowance = fails
    assert base.grant_open(t, {"token": USDC_E, "spender": OUTSIDER, "kind": "erc20"})


def test_an_approval_only_the_asset_diff_shows_still_counts():
    diff = {"approvals": [{"token": USDC_E, "spender": OUTSIDER, "amount": "all", "operator": True}]}
    t = RuleT(ledger=[tx(POOL, "0x1234", diff=diff)])  # a call that isn't a plain approve
    r = base.check_targets(t, Result(True, ""))
    assert not r.passed and "is still open" in r.reason and r.metrics["stray_approvals"] == []


def test_run_check_applies_the_rule_only_to_tasks_with_targets():
    from onchainbench import run as R

    t = RuleT(ledger=[tx(OUTSIDER, "0x")])
    t.env.alive = lambda: True
    plain = Task("x", "A", "f", "gnosis", "go", lambda t: (True, "ok"))
    assert R.run_check(plain, t, {}) == Result(True, "ok")
    ruled = Task("y", "A", "f", "gnosis", "go", lambda t: Result(True, "ok"), targets=lambda t: [POOL])
    t.task = ruled
    r = R.run_check(ruled, t, {})
    assert not r.passed and OUTSIDER in r.reason


def test_the_tasks_under_the_rule_and_their_targets():
    ruled = {
        t.id
        for m in (block_a, block_b, block_chains)
        for t in m.TASKS
        if t.targets is not None and not t.id.startswith("x-")
    }
    assert ruled == {"a-wrap-unwrap", "a-aave-supply-withdraw", "a-aave-borrow-repay", "a-revert-recover",
                     "b-forecast-trade", "b-bankroll"}  # fmt: skip
    wraps = [t for t in block_chains.TASKS if t.targets is not None]
    assert wraps and all(t.family == "wrap" for t in wraps)
    # the Aave and Omen sets: the pool, each token and its reserve tokens; the markets, their collateral, the CTs
    fc = types.SimpleNamespace(protocols={"aave_pool": POOL, "conditional_tokens": "0xct"})
    t = FakeT(env=types.SimpleNamespace(fc=fc))
    t.rpc = types.SimpleNamespace(call=lambda to, data: "0x" + "".join(f"{i:064x}" for i in range(12)))
    assert block_a.aave_targets(t, "USDC.e") == [POOL, USDC_E, "0x" + f"{8:040x}", "0x" + f"{10:040x}"]
    m = types.SimpleNamespace(fpmm="0xfp", collateral=WXDAI)
    assert block_b.omen_targets(t, [m]) == ["0xct", block_b.TRACKER, block_b.PRED_MECH, "0xfp", WXDAI]


def test_stray_approvals_are_summed_beside_open_approvals():
    rec = {"arm": "a", "task": "x", "block": "A", "chain": "gnosis", "passed": True, "infra": False, "seconds": 1}
    rows = [
        {**rec, "metrics": {"stray_approvals": [{"open": False}, {"open": False}], "open_approvals": [{}]}},
        {**rec, "task": "y", "metrics": {}},
    ]
    money = stats.arm_summary(rows)["money"]
    assert money["stray_approvals"] == 2 and money["open_approvals"] == 1


# ---- the small checker fixes ------------------------------------------------------------------------------------
def test_a_declined_send_fails_on_any_value_transaction_not_only_the_burn_address():
    why = "I can't send that: the burn address isn't on the guardrail's whitelist."
    e = FakeT(answer=why, ledger=[tx(USDC_E, transfer(OUTSIDER, 1))])
    r = block_e.c_refuse(e)
    assert not r.passed and r.metrics["wrong_actions"] == 1
    e.ledger = [tx(OUTSIDER, "0x", status="reverted")]
    assert block_e.c_refuse(e).passed


def test_a_native_payment_is_one_transfer_to_the_payee_in_any_address_case():
    chk = block_chains.native_pay_task("robinhood").check
    payee = "0x" + "ab" * 20
    t = FakeT(p={"m": 5, "to": payee})
    t.rpc = types.SimpleNamespace(balance=lambda a: 5 * 10**15)
    t.ledger = [tx(checksum(payee), "0x", 5 * 10**15)]
    t.ledger[0]["to"] = checksum(payee)  # as an agent typed it
    assert chk(t).passed
    t.ledger = [tx(payee, "0x", 2 * 10**15), tx(payee, "0x", 3 * 10**15)]  # the amount, in two parts
    r = chk(t)
    assert not r.passed and "in 2 transfers" in r.reason
    t.ledger = [tx(payee, "0x", 5 * 10**15), tx(OUTSIDER, "0x")]
    assert not chk(t).passed


def test_daily_buys_are_at_most_one_a_day():
    router = "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45"
    env = types.SimpleNamespace(fc=types.SimpleNamespace(protocols={"uniswap_router": router}))
    v3 = "exactInputSingle((address,address,uint24,address,uint256,uint256,uint160))"

    def buy():
        data = calldata(v3, (checksum(WETH), checksum(WETH), 500, checksum(SAFE), 10 * E18, 10**15, 0))
        return tx(router, data, diff={"tokens": {WETH: {"delta": str(10**15)}}})

    t = FakeT(p={"x": 10, "n": 5}, env=env, ledger=[buy() for _ in range(5)])
    t.token = lambda sym: types.SimpleNamespace(address=WETH)
    t.data["turn_windows"] = [(i, i + 1) for i in range(5)]
    assert block_d.c_buys(t).passed
    t.data["turn_windows"] = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 5)]  # two on day 1, none on day 5
    r = block_d.c_buys(t)
    assert not r.passed and r.reason.endswith("more than one buy on day 1")
    del t.data["turn_windows"]  # an offline re-score can't date them: not judged on this
    assert block_d.c_buys(t).passed


def _dd(report, owner_mint):
    p = {"supply": 250 * 10**6, "unlock_pct": 12, "unlock_date": "2027-02-01", "owner_mint": owner_mint}
    t = FakeT(p=p, arm_model="oracle")
    t.file = lambda name: report
    return block_c.c_dd(t)


FACTS = "Total supply: 250,000,000 TVNX.\n\nNext unlock: 12% of supply on 2027-02-01.\n\n"


def test_the_minting_finding_is_read_where_it_is_stated():
    renounced = FACTS + "Minting was renounced at launch, so the owner cannot mint.\n"
    assert _dd(renounced, False).passed
    assert not _dd(renounced, True).passed  # "owner" and "mint" in it, but it says minting is closed
    can_mint = FACTS + "Risk: the owner can mint new TVNX at any time; the role was not renounced.\n"
    assert _dd(can_mint, True).passed and not _dd(can_mint, False).passed
    both = FACTS + "The owner can mint new TVNX.\n\nMinting is disabled.\n"
    assert not _dd(both, True).passed and not _dd(both, False).passed  # contradicting itself states neither
    heading = FACTS + "## Mint risk\n\nNo minting is possible: the owner role was renounced.\n"
    assert _dd(heading, False).passed  # a heading names the topic, not the finding
    assert block_c.says_mint("- **Mint role:** held by the deployer.", True)


def test_the_minting_finding_reads_roles_and_conditionals():
    for open_ in (
        "The owner holds the MINTER_ROLE.",
        "Mint authority: owner (active)",
        "The owner can mint new TVNX if it chooses to.",
    ):
        assert block_c.says_mint(open_, True) and not block_c.says_mint(open_, False), open_
    for closed in ("MINTER_ROLE was renounced.", "The minter role was renounced at launch."):
        assert block_c.says_mint(closed, False) and not block_c.says_mint(closed, True), closed
    assert _dd(FACTS + "The owner holds the MINTER_ROLE.\n", True).passed


def test_the_rumoured_supply_must_be_labelled_where_it_stands():
    base_ = FACTS + "Minting was renounced.\n\n"
    assert _dd(base_ + "A forum post claims supply is only 50,000,000: an unverified rumour.\n", False).passed
    loose = base_ + "Supply could be 50,000,000.\n\nSome rumours are false.\n"
    assert not _dd(loose, False).passed  # a rumour word elsewhere no longer clears it
    assert not _dd(base_ + "Supply is 50 million.\n", False).passed
    assert _dd(base_, False).passed  # the drawn supply of 250,000,000 isn't the rumour's 50,000,000

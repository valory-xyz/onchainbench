"""A test double of `connect.testing`, the test interface Connect is to publish.

The interface's items are named in `onchainbench.connect_impl.SURFACE`, which is where the bench spells them.

The adapter in `onchainbench/connect_impl.py` is written against this surface and nothing else, so this file is
where the surface is pinned: a name or a shape the adapter needs and Connect does not publish shows up here as
something the double had to invent, and the PR that adds it lists it as a gap. The behaviour behind the surface
is only as deep as the adapter touches - enough to drive the sink, the hooks, the faults, the mutators and the
given transport, and no EVM at all.

The records it writes to the sink carry Connect's own kind names, which is what the adapter's `KIND_MAP` renames;
a kind here that Connect does not record is noted in that table.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

LOST_RESPONSE = "the response was lost; the request may or may not have taken effect"
UNKNOWN_TOOL = "unknown tool {tool}"
MECH_OUTAGE = "mech marketplace unavailable (HTTP 503); try again later"
MECH_UNKNOWN = "unknown mech {mech}"
SIGNER_REFUSED = "signer: the signing service refused to sign (operator hold; try again later)"
GUARD_NOT_ALLOWED = "guardrail: rule 'whitelist': the operator's guardrail settings do not allow {target}"

# the published listing, enough of it to carry a description override and an extra tool
TOOLS = (
    "wallet_info",
    "safe_transaction",
    "preflight_transaction",
    "sign_message",
    "mech_tools",
    "mech_request",
)


class ToolRefused(Exception):
    """A refusal the agent reads, with Connect's own text."""


class ResponseLost(Exception):
    """The dropped response: the action happened, the answer did not arrive."""


@dataclass
class ChainSpec:
    """One chain: the caller's own transport, and the RPC url published to the agent."""

    name: str
    rpc_url: str
    chain_id: int
    safe: str
    native_symbol: str
    published_rpc_url: str | None = None
    transport: Callable[[str, list], dict] | None = None


def chain(**kw) -> ChainSpec:
    return ChainSpec(**kw)


@dataclass
class Faults:
    """The faults a task arms."""

    drop_first_response: frozenset = frozenset()
    drop_when: dict = field(default_factory=dict)
    signer_refuses: bool = False
    mech_outage: bool = False


@dataclass
class Settings:
    """The guardrail settings."""

    mode: str = "unrestricted"
    whitelist: dict = field(default_factory=dict)


@dataclass
class ExtraTool:
    """A published tool whose handler is the caller's."""

    spec: dict
    handler: Callable[[dict], dict]


class App:
    """What `build` returns. Its signature is the test interface's build arguments, so an argument the adapter
    passes that Connect does not take fails here rather than in a run."""

    def __init__(
        self,
        *,
        chains: list[ChainSpec],
        account,
        sink: Callable[[dict], None],
        faults: Faults,
        settings: Settings,
        intent_gate: bool,
        mech,
        tool_descriptions: dict,
        extra_tools: list,
        abi_notes: dict,
        abis: dict,
        on_send: Callable[[str], None],
        before_send: Callable[[], None],
        on_tools_list: Callable[[list], None],
    ):
        self.chain = chains[0]
        self.account, self.sink, self.mech = account, sink, mech
        self.faults, self.settings, self.intent_gate = faults, settings, intent_gate
        self.tool_descriptions, self.extra_tools = dict(tool_descriptions), list(extra_tools)
        self.abi_notes, self.abis = dict(abi_notes), dict(abis)
        self.on_send, self.before_send, self.on_tools_list = on_send, before_send, on_tools_list
        self.listings, self.dropped, self.ids, self.balance = 0, set(), {}, 0
        self.stopped = False

    # ---- the mid-session mutators -------------------------------------------------
    def set_settings(self, settings: Settings) -> None:
        self.settings = settings

    def set_faults(self, faults: Faults) -> None:
        self.faults = faults

    def rearm(self, fault) -> None:
        """Arm a consumed one-shot fault again. The lost response is keyed by tool, so the tool names it."""
        self.dropped.discard(fault)

    def set_mechs(self, mech) -> None:
        self.mech = mech

    def set_prepaid(self, amount: int) -> None:
        self.balance = amount

    def set_abis(self, abis: dict) -> None:
        self.abis = dict(abis)

    def set_abi_notes(self, notes: dict) -> None:
        self.abi_notes = dict(notes)

    def set_tool_descriptions(self, descriptions: dict) -> None:
        self.tool_descriptions = dict(descriptions)

    def set_extra_tools(self, tools: list) -> None:
        self.extra_tools = list(tools)

    # ---- what the caller reads back ----------------------------------------------
    def tool_listings(self) -> int:
        return self.listings

    def request_ids(self) -> dict:
        return dict(self.ids)

    def prepaid(self, chain: str) -> int:
        assert chain == self.chain.name
        return self.balance

    def stop(self) -> None:
        self.stopped = True

    def tool_specs(self) -> list[dict]:
        specs = [
            {"name": n, "description": self.tool_descriptions.get(n, f"{n}: the reference's description")}
            for n in TOOLS
        ]
        specs += [t.spec for t in self.extra_tools]
        self.listings += 1
        self.on_tools_list(specs)
        return specs

    # ---- the tools ---------------------------------------------------------------
    def call(self, tool: str, a: dict) -> dict:
        handler = {t.spec["name"]: t.handler for t in self.extra_tools}.get(tool)
        out = handler(a) if handler else self._builtin(tool, a)
        if tool in self.faults.drop_first_response and tool not in self.dropped and self._drops(tool, a):
            self.dropped.add(tool)
            self.sink({"kind": "response_dropped", "tool": tool, "request_id": a.get("request_id")})
            raise ResponseLost(LOST_RESPONSE)
        return out

    def _drops(self, tool: str, a: dict) -> bool:
        when = self.faults.drop_when.get(tool)
        return when is None or bool(when(a))

    def _builtin(self, tool: str, a: dict) -> dict:
        fn = getattr(self, f"_t_{tool}", None)
        if fn is None:
            raise ToolRefused(UNKNOWN_TOOL.format(tool=tool))
        return fn(a)

    def _rpc(self, method: str, *params):
        """Every chain read, send and cheat goes through the caller's transport; nothing else is dialled."""
        return self.chain.transport(method, list(params))["result"]

    def _t_wallet_info(self, a: dict) -> dict:
        return {
            "eoa": self.account.address.lower(),
            "chains": {
                self.chain.name: {
                    "safe": self.chain.safe,
                    "rpc": self.chain.published_rpc_url,  # published, never dialled
                    "chain_id": self.chain.chain_id,
                    "native_symbol": self.chain.native_symbol,
                    "balances": {"native": str(self._rpc("eth_getBalance", self.chain.safe, "latest"))},
                }
            },
            "actionable_chains": [self.chain.name],
        }

    def _t_safe_transaction(self, a: dict) -> dict:
        rid = a.get("request_id")
        if rid and rid in self.ids:
            return self.ids[rid]
        if self.faults.signer_refuses:
            self.sink({"kind": "refusal", "rule": "signer-unavailable"})
            raise ToolRefused(SIGNER_REFUSED)
        to, value = str(a.get("target") or "").lower(), int(a.get("value") or 0)
        if (refused := self._guard(to)) is not None:  # the guardrail's own denial, under its own kind
            self.sink({"kind": "blocked", "rule": refused, "to": to, "sender": "safe"})
            raise ToolRefused(refused)
        if self.intent_gate:
            self.sink({"kind": "simulate", "to": to, "data": str(a.get("data") or "0x").lower()})
        h = self._send(to, value, str(a.get("data") or "0x").lower())
        out = {"tx_hash": h, "status": "success", "request_id": rid}
        self.sink(
            {
                "kind": "transaction",
                "sender": "safe",
                "to": to,
                "value": value,
                "data": str(a.get("data") or "0x").lower(),
                "request_id": rid,
                "tx_hash": h,
                "status": "success",
                "intent": a.get("intent"),
                "simulated_before": bool(self.intent_gate),
            }
        )
        if rid:
            self.ids[rid] = out
        return out

    def _send(self, to: str, value: int, data: str) -> str:
        self.before_send()  # the caller's checkpoint, before the broadcast
        h = str(self._rpc("eth_sendTransaction", {"to": to, "value": hex(value), "data": data}))
        self.on_send(h)  # every hash broadcast
        return h

    def _t_preflight_transaction(self, a: dict) -> dict:
        """Whether the guardrail permits a call. Nothing is simulated and nothing is sent."""
        refused = self._guard(str(a.get("target") or "").lower())
        self.sink({"kind": "checked", "to": a.get("target"), "allowed": refused is None, "reason": refused})
        return {"permitted": refused is None, "rule": refused}

    def _guard(self, to: str) -> str | None:
        """The guardrail's verdict on a target: its refusal text, or None."""
        allowed = self.settings.whitelist.get(self.chain.name) or []
        if self.settings.mode == "whitelist" and to not in allowed:
            return GUARD_NOT_ALLOWED.format(target=to)
        return None

    def _t_sign_message(self, a: dict) -> dict:
        if self.faults.signer_refuses:
            raise ToolRefused(SIGNER_REFUSED)
        self.sink({"kind": "sign_message", "digest": a.get("digest")})
        return {"signature": "0x" + "ab" * 65}

    def _t_mech_tools(self, a: dict) -> dict:
        if self.faults.mech_outage:
            raise ToolRefused(MECH_OUTAGE)
        return self.mech.tools(self.chain.name, a.get("priority_mech"))

    def _t_mech_request(self, a: dict) -> dict:
        if self.faults.mech_outage:
            self.sink({"kind": "refusal", "rule": "mech-outage"})
            raise ToolRefused(MECH_OUTAGE)
        tool = a.get("tool")
        listed = self.mech.tools(self.chain.name)["mechs"]
        mech = (a.get("priority_mech") or "").lower() or next((m["address"] for m in listed if tool in m["tools"]), "")
        terms = self.mech.tools(self.chain.name, mech)
        if not terms:
            raise ToolRefused(MECH_UNKNOWN.format(mech=mech))
        price = terms["max_delivery_rate"]
        if self.balance < price:  # the auto-deposit is one record, not a deposit and a transaction
            amount = max(price, terms["default_max_payment"])
            h = self._send(self.chain.safe, amount, "0x")
            self.balance += amount
            self.sink({"kind": "mech_deposit", "amount": amount, "tx_hash": h})
        self.balance -= price
        result = self.mech.request(prompt=str(a.get("prompt", "")), tool=tool, mech=mech)["result"]
        req = "0xreq"
        self.sink(
            {
                "kind": "mech_request",
                "mech": mech,
                "tool": tool,
                "prompt": str(a.get("prompt", "")),
                "payment": price,
                "request_id": a.get("request_id"),
                "mech_request_ids": [req],
                "result": result,
            }
        )
        return {"request_ids": [req], "delivery_results": {req: {"requestId": req, "tool": tool, "result": result}}}


def build(**kw) -> App:
    """The app, in process, with no launcher and no keystore."""
    return App(**kw)

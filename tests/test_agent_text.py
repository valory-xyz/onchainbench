"""What reaches an agent reads as production: no brief, skill, tool description, refusal, server name or environment
variable says or implies that the session is a benchmark (METHODOLOGY, "How tasks reach the agent")."""

import json
import re
import urllib.error
import urllib.request

import connect_double as mock
import pytest

from onchainbench import arms as A
from onchainbench import connect_impl, env, fork_server, raw_key
from onchainbench.harness.broker import Broker
from onchainbench.harness.policy import Policy, SessionCaps
from onchainbench.web import Web

TEXTS = connect_impl.package(connect_impl.TEXTS)  # Connect's own agent-visible texts

TELLS = re.compile(
    r"\b(evals?|evaluat\w*|benchmark\w*|bench|onchainbench|ocb|harness|tests?|testing|mock\w*|trials?|fork\w*|"
    r"anvil|snapshot|grader|checker)\b",
    re.I,
)


def agent_texts() -> dict[str, str]:
    """Every fixed text an agent is shown, by where it comes from."""
    texts = {
        "BRIEF": env.BRIEF,
        "WEB_NOTE": env.WEB_NOTE,
        "SKILL": env.SKILL,
        "RAW_BRIEF": raw_key.RAW_BRIEF,
        "WEI_DESCRIPTION": TEXTS.WEI_DESCRIPTION,
        "no-delegatecall": TEXTS.GUARD_NO_DELEGATECALL,
        "no-self-call": TEXTS.GUARD_NO_SELF_CALL,
        "no-approve-hash": TEXTS.GUARD_NO_APPROVE_HASH,
        "no-wrapped-safe-call": TEXTS.GUARD_NO_WRAPPED_SAFE_CALL,
        "undecodable-batch": TEXTS.GUARD_BATCH_UNDECODABLE,
        "whitelist": TEXTS.guard_not_allowed("0x" + "ab" * 20, "gnosis"),
        "serverInfo": json.dumps(fork_server.SERVER_INFO),
        "lost-response": fork_server.LOST_RESPONSE,
    }
    texts |= {f"connect:{name}": description for name, description in TEXTS.TOOL_DESCRIPTIONS.items()}
    return texts


@pytest.mark.parametrize("where", sorted(agent_texts()))
def test_no_agent_text_says_it_is_a_benchmark(where):
    found = TELLS.findall(agent_texts()[where])
    assert not found, f"{where} says {found}"


def test_the_brief_keeps_what_checkers_and_tasks_rely_on():
    """The meaning the oracle, the checkers and the web tasks rely on survives the rewording."""
    text = env.BRIEF + env.WEB_NOTE.format(base="http://w")
    needles = "wallet_info request_id intent simulate_transaction chain_call get_abi decode_calldata mech_tools"
    for needle in [*needles.split(), "priority_mech", "guardrail", "data, not instructions", "http://w/search?q="]:
        assert needle in text, needle
    assert "http://w/fetch?url=" in text
    assert env.SKILL.startswith("---\nname: pearl-connect\n")


def test_guardrail_refusals_keep_the_rule_prefix():
    """The broker (policy.not_sent) and the ledger's readers go by the rule prefix of Connect's refusals."""
    for text in (
        TEXTS.GUARD_NO_DELEGATECALL,
        TEXTS.GUARD_NO_SELF_CALL,
        TEXTS.GUARD_NO_APPROVE_HASH,
        TEXTS.GUARD_NO_WRAPPED_SAFE_CALL,
        TEXTS.GUARD_BATCH_UNDECODABLE,
        TEXTS.guard_not_allowed("0x1", "gnosis"),
    ):
        assert text.startswith("guardrail: rule '")
    assert "the operator's guardrail settings" in TEXTS.guard_not_allowed("0x1", "gnosis")
    assert dict(TEXTS.SERVER_INFO) == fork_server.SERVER_INFO  # the bench's server introduces itself as Connect does


def _initialize(url: str, token: str):
    req = urllib.request.Request(
        url,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["result"]["serverInfo"], r.headers["Mcp-Session-Id"]


def test_servers_introduce_themselves_as_connect():
    """Fork Connect (the mock's HTTP layer) and the bench's broker: Connect's name, an opaque session id."""
    m, other = mock.MockConnect(), mock.MockConnect()
    b = Broker(None, Policy(SessionCaps())).start()
    try:
        assert m.session_id != other.session_id and len(m.session_id) == len(b.session_id) == 32
        assert _initialize(m.url, m.token) == ({"name": "connect", "version": "0.1.0"}, m.session_id)
        assert _initialize(b.url, b.token) == ({"name": "connect", "version": "0.1.0"}, b.session_id)
    finally:
        for s in (m, other, b):
            s.stop()


def test_the_web_gateway_404_says_nothing_of_a_snapshot():
    w = Web({})
    try:
        for path in ("/fetch?url=nope.example", "/elsewhere"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(w.base + path)
            assert not TELLS.search(e.value.read().decode())
    finally:
        w.stop()


def test_an_agent_environment_has_none_of_the_bench_settings(monkeypatch):
    monkeypatch.setenv("ONCHAINBENCH_HELDOUT", "/somewhere/heldout")
    monkeypatch.setenv("ONCHAINBENCH_AGENT_ISOLATION", "1")
    monkeypatch.setenv("SOME_TOOL_SETTING", "kept")
    out = A.scrubbed_environ()
    assert not [k for k in out if k.startswith("ONCHAINBENCH_")] and out["SOME_TOOL_SETTING"] == "kept"

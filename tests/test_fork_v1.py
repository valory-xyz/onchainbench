"""Connect's model path on the fork (`/v1/models`, `/v1/chat/completions`, `x-connect-boot-id`) and the held answer
(a send answered late as one that may have landed, or never if the client hangs up first): the HTTP contract an
agent that buys its completions through Connect, or classifies a send's outcome, relies on."""

import importlib
import json
import shutil
import socket
import struct
import threading
import time
import types
import urllib.error
import urllib.request

import pytest

from onchainbench import connect_impl as CI
from onchainbench import fork_completions as FC
from onchainbench.env import ChainEnv
from onchainbench.fork_connect import LLM_MECH, ForkConnect
from onchainbench.fork_server import (
    BOOT_ID_HEADER,
    IDEMPOTENCY_HEADER,
    LOST_RESPONSE,
    Server,
    Timeoutish,
    ToolError,
    send_unknown_words,
)

H = "0x" + "ab" * 32


def _req(url, token, body=None, headers=None, method=None):
    """(status, headers, body) of one request; an error status is an answer too."""
    data = body if isinstance(body, bytes) else (None if body is None else json.dumps(body).encode())
    h = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=h, method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"null")


def _base(srv):
    return srv.url.removesuffix("/mcp/")


@pytest.fixture
def plain():
    srv = Server(types.SimpleNamespace(ledger=[], rpc_url=""))
    yield srv
    srv.stop()


def test_the_base_server_serves_no_model_and_says_so_as_openai_does(plain):
    base = _base(plain)
    code, h, body = _req(base + "/v1/models", plain.token)
    assert code == 200 and body == {"object": "list", "data": []} and h[BOOT_ID_HEADER] == plain.boot_id
    code, h, body = _req(base + "/v1/chat/completions", plain.token, {"model": "chat", "messages": []})
    assert code == 404 and body["error"]["code"] == "model_not_found" and h[BOOT_ID_HEADER] == plain.boot_id
    # a refusal of the token reads as OpenAI words it, with the boot id; the other routes keep their own
    code, h, body = _req(base + "/v1/models", "wrong")
    assert code == 401 and body["error"]["type"] == "authentication_error" and h[BOOT_ID_HEADER] == plain.boot_id
    code, _, body = _req(base + "/v1/chat/completions", "wrong", {})
    assert code == 401 and body["error"]["code"] == "http-401"
    code, h, body = _req(base + "/wallet", "wrong")
    assert code == 401 and body == {"detail": "unauthorized"} and BOOT_ID_HEADER not in h
    code, h, body = _req(base + "/v1/chat/completions", plain.token, b"{not json")
    assert code == 400 and body["error"]["code"] == "invalid-body" and h[BOOT_ID_HEADER] == plain.boot_id
    assert plain.held_answer("safe_transaction", {}, {"tx_hash": H}) is None and plain.hold_seconds() == 0.0
    assert plain.hold_ended("answered") is None
    other = Server(types.SimpleNamespace(ledger=[], rpc_url=""))
    try:
        assert other.boot_id != plain.boot_id  # one per server: a restart reads as a new process
    finally:
        other.stop()


@pytest.mark.parametrize("held", [True, False])
def test_the_send_unknown_words_are_connects_own(held):
    CI.package()  # binds the installed distribution's `connect`
    errors = importlib.import_module("connect.signer_errors")
    assert send_unknown_words(H, held) == str(errors.SendUnknown(H, held))
    assert errors.SEND_UNKNOWN in send_unknown_words(H, held)


class HoldingServer(Server):
    """A server whose sends go through and whose answers it holds for `seconds`."""

    def __init__(self, seconds):
        self.seconds, self.ended = seconds, []
        super().__init__(types.SimpleNamespace(ledger=[], rpc_url=""))

    def call(self, tool, a, via):
        return {"tx_hash": H, "via": via}

    def held_answer(self, tool, a, out):
        return send_unknown_words(out["tx_hash"], bool(a.get("request_id"))) if tool == "safe_transaction" else None

    def hold_seconds(self):
        return self.seconds

    def hold_ended(self, how):
        self.ended.append(how)


@pytest.fixture
def holding():
    srv = HoldingServer(0.6)
    yield srv
    srv.stop()


def test_a_held_send_is_answered_late_as_one_that_may_have_landed_over_rest_and_mcp(holding):
    base = _base(holding)
    start = time.monotonic()
    code, _, body = _req(base + "/safe-transaction", holding.token, {"request_id": "r1"})
    assert code == 400 and "may have been sent as " + H in body["detail"] and "request_id stays held" in body["detail"]
    assert time.monotonic() - start >= 0.6 and holding.ended == ["answered"]
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "safe_transaction", "arguments": {}}}
    code, _, body = _req(holding.url, holding.token, msg)
    assert body["result"]["isError"] and "or the account's nonce" in body["result"]["content"][0]["text"]
    msg["params"]["name"] = "wallet_info"  # not held: answered at once
    code, _, body = _req(holding.url, holding.token, msg)
    assert body["result"]["structuredContent"] == {"tx_hash": H, "via": "mcp"} and len(holding.ended) == 2


def _raw(srv, body: bytes, path="/safe-transaction") -> socket.socket:
    s = socket.create_connection(srv.server.server_address, timeout=5)
    head = f"POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {srv.token}\r\nContent-Length: {len(body)}\r\n"
    s.sendall(head.encode() + b"\r\n" + body)
    return s


def _until(cond, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not cond():
        time.sleep(0.05)
    return cond()


def test_a_client_that_hangs_up_while_its_answer_is_held_gets_none(holding):
    """Its harness killed the command waiting on the send: the server stops holding and answers no one."""

    def gone(body=b"{}", path="/safe-transaction", reset=False):
        s = _raw(holding, body, path)
        time.sleep(0.2)  # the request is read and its answer held (a reset sooner would discard the request)
        if reset:  # a reset, not a close: gone as well
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()

    gone()
    assert _until(lambda: holding.ended == ["client_gone"])
    gone(reset=True)
    assert _until(lambda: holding.ended == ["client_gone", "client_gone"])
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "safe_transaction"}}
    gone(json.dumps(call).encode(), "/mcp")  # over MCP too
    assert _until(lambda: holding.ended == ["client_gone"] * 3)


def test_a_client_still_there_with_more_bytes_waiting_is_answered_after_the_hold(holding):
    s = _raw(holding, b"{}")
    time.sleep(0.2)
    s.sendall(b"x")  # bytes of another request: still connected
    reply = b""
    try:  # HTTP/1.0: the server closes after its answer, with a reset on some systems (the "x" it never read)
        while chunk := s.recv(4096):
            reply += chunk
    except ConnectionResetError:
        pass
    s.close()
    assert reply.startswith(b"HTTP/1.0 400")
    assert b"may have been sent" in reply and holding.ended == ["answered"]


def test_the_lock_is_free_while_an_answer_is_held(holding):
    """The agent's other calls go on while one answer is held (it may read the chain, or replay the send)."""
    done = threading.Event()
    threading.Thread(target=lambda: (_req(_base(holding) + "/safe-transaction", holding.token, {}), done.set())).start()
    time.sleep(0.2)
    assert holding.lock.acquire(timeout=0.1)  # free during the hold
    holding.lock.release()
    assert done.wait(5)


# ---- the fork's held answer (ForkConnect's half) ---------------------------------------------------------------
def test_the_fork_holds_the_first_send_the_task_keys_and_records_how_it_ended():
    s = types.SimpleNamespace(hold_answer={"safe_transaction": lambda a: a.get("to") == "0xpay"}, hold_s=7.0, held=[])
    fc = types.SimpleNamespace(s=s)
    assert ForkConnect.held_answer(fc, "wallet_info", {}, {"tx_hash": H}) is None  # no fault for that tool
    assert ForkConnect.held_answer(fc, "safe_transaction", {"to": "0xother"}, {"tx_hash": H}) is None  # not keyed
    assert ForkConnect.held_answer(fc, "safe_transaction", {"to": "0xpay"}, {"ok": False}) is None  # sent nothing
    assert ForkConnect.held_answer(fc, "safe_transaction", {"to": "0xpay"}, "text") is None
    text = ForkConnect.held_answer(fc, "safe_transaction", {"to": "0xpay", "request_id": "r"}, {"tx_hash": H})
    assert text == send_unknown_words(H, True) and s.held == [{"tool": "safe_transaction", "tx_hash": H, "ended": None}]
    assert ForkConnect.held_answer(fc, "safe_transaction", {"to": "0xpay"}, {"tx_hash": H}) is None  # one-shot
    assert ForkConnect.hold_seconds(fc) == 7.0
    ForkConnect.hold_ended(fc, "client_gone")
    assert s.held[-1]["ended"] == "client_gone"
    fc.completions = types.SimpleNamespace(models=lambda: "listing", answer=lambda body, key: (body, key))
    assert ForkConnect.models(fc) == "listing" and ForkConnect.chat_completion(fc, {"m": 1}, "k") == ({"m": 1}, "k")


# ---- the completions -------------------------------------------------------------------------------------------
class FakeFork:
    def __init__(self, answer=None, raises=None):
        self.s = types.SimpleNamespace(chain="gnosis")
        self.answer, self.raises, self.calls = answer, raises, []

    def call(self, tool, a, via):
        self.calls.append((tool, a, via))
        if self.raises is not None:
            raise self.raises
        return self.answer


def _delivered(text="hello"):
    return {"payment": 100, "request_ids": ["chatcmpl-k1"], "delivery_results": {"r": {"result": {"content": text}}}}


USER = [{"role": "user", "content": "hi"}]


def _ask(fork, body=None, key="k1"):
    return FC.Completions(fork, LLM_MECH.upper()).answer({"model": "chat", "messages": USER} | (body or {}), key)


def test_a_completion_is_one_mech_request_answered_as_openai_with_connects_block():
    fork = FakeFork(_delivered("hello"))
    code, body, headers = _ask(fork)
    assert code == 200 and headers == {} and body["choices"][0]["message"] == {"role": "assistant", "content": "hello"}
    assert body["id"] == "chatcmpl-k1" and body["model"] == "chat@gnosis" and body["object"] == "chat.completion"
    assert body["connect"] == {"chain": "gnosis", "mech": LLM_MECH, "request_ids": ["chatcmpl-k1"], "payment": 100}
    assert body["usage"] == {"cost": 0.0}  # the fork's payment is no money: the bench prices the backing model
    ((tool, args, via),) = fork.calls
    assert (tool, via) == ("mech_request", "v1") and args["tool"] == "chat" and args["priority_mech"] == LLM_MECH
    assert args["request_id"] == "chatcmpl-k1" and json.loads(args["prompt"]) == USER
    fork.answer = {"payment": 5, "delivery_results": {"r": {"result": {"content": "x"}}}}
    code, body, _ = _ask(fork, key=None)  # no key: a name of its own, and the request id its answer
    assert code == 200 and body["connect"]["request_ids"] == [body["id"]] and len(body["id"]) > len("chatcmpl-")


def test_the_listing_and_the_names_that_select_the_model():
    c = FC.Completions(FakeFork(), LLM_MECH)
    assert c.models()["data"] == [{"id": "chat@gnosis", "object": "model", "created": 0, "owned_by": "olas-mech"}]
    for name in ("", "chat", "chat@gnosis", "gnosis", f"chat@{LLM_MECH}", LLM_MECH.upper()):
        assert c.served(name), name
    for name in ("chat@base", "gpt-4", "chat@0x" + "11" * 20):
        assert not c.served(name), name


REFUSED = {
    "a bad key": ({}, " ", "invalid-idempotency-key"),
    "a long key": ({}, "k" * 201, "invalid-idempotency-key"),
    "no messages": ({"messages": []}, "k", "invalid-body"),
    "n 2": ({"n": 2}, "k", "n-unsupported"),
    "tools": ({"tools": [{"type": "function"}]}, "k", "tools-unsupported"),
    "another model": ({"model": "chat@base"}, "k", "model_not_found"),
    "a message not an object": ({"messages": ["hi"]}, "k", "invalid-body"),
    "no messages field": ({"messages": None}, "k", "invalid-body"),
    "messages not a list": ({"messages": "hi"}, "k", "invalid-body"),
    "a model not a string": ({"model": 3}, "k", "invalid-body"),
    "a tool role": ({"messages": [*USER, {"role": "tool", "content": "x"}]}, "k", "invalid-message"),
    "a tool call": ({"messages": [*USER, {"role": "assistant", "tool_calls": [{}]}]}, "k", "invalid-message"),
    "an image part": ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, "k", "invalid-message"),
    "no user text": ({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": " "}]}, "k", ""),
    "too long": ({"messages": [{"role": "user", "content": "x" * 100_001}]}, "k", "context_length_exceeded"),
}


@pytest.mark.parametrize("key", list(REFUSED))
def test_a_request_the_chat_mech_cant_serve_is_refused_before_anything_is_paid(key):
    body, idem, code = REFUSED[key]
    fork = FakeFork(_delivered())
    status, out, headers = _ask(fork, body, idem)
    assert 400 <= status < 500 and out["error"]["type"] == "invalid_request_error" and headers == {}
    assert out["error"]["code"] == (code or "invalid-message") and not fork.calls


# ---- against Connect's own route, built in process through its test interface (no chain, nothing paid) ----------
@pytest.fixture(scope="module")
def connect_v1():
    """Connect's own `/v1` routes over one chain no call dials, and a client for them; skipped without the package."""
    try:
        testing = CI.package()
    except CI.ConnectNotWired as missing:
        pytest.skip(f"needs the bench's `olas-connect` dependency ({missing})")
    from starlette.testclient import TestClient

    mech = types.SimpleNamespace(
        tools=lambda chain, priority_mech=None: (
            {"mechs": [{"address": LLM_MECH, "tools": ["chat"], "max_delivery_rate": 7}]}
            if priority_mech is None
            else {"max_delivery_rate": 7, "payment_token": "native", "default_max_payment": 70}
        ),
        request=lambda prompt, tool, mech=None: {"result": {"content": "hello"}},
        result=lambda request_id: {},
    )
    app = testing.build([testing.chain("gnosis", "http://127.0.0.1:9", 100, "0x" + "11" * 20, "xDAI")], mech=mech)
    client = TestClient(app.server, base_url="http://127.0.0.1", raise_server_exceptions=False)
    yield app, client, {"Authorization": f"Bearer {app.token}"}
    app.stop()


def _connects(connect_v1, body, key=None):
    """(status, body, the payment header) of Connect's own answer to one request."""
    _, client, auth = connect_v1
    r = client.post(
        "/v1/chat/completions", headers=auth | ({IDEMPOTENCY_HEADER: key} if key is not None else {}), json=body
    )
    return r.status_code, r.json(), {k: v for k, v in r.headers.items() if k == FC.RETRY_HEADER}


SAME_AS_CONNECT = {
    **{name: {"model": "chat", "messages": USER} | body for name, (body, key, _) in REFUSED.items() if key == "k"},
    "no messages key": {"model": "chat"},
    "a model null": {"model": None, "messages": USER},
    "not an object": [1, 2],
}


@pytest.mark.parametrize("name", list(SAME_AS_CONNECT))
def test_a_refusal_is_connects_own_answer_word_for_word(connect_v1, name):
    body = SAME_AS_CONNECT[name]
    assert FC.Completions(FakeFork(_delivered()), LLM_MECH).answer(body, None) == _connects(connect_v1, body)


@pytest.mark.parametrize("key", ["", "k" * 201])
def test_a_bad_idempotency_key_is_refused_in_connects_words(connect_v1, key):
    body = {"model": "chat", "messages": USER}
    assert FC.Completions(FakeFork(_delivered()), LLM_MECH).answer(body, key) == _connects(connect_v1, body, key)


def test_the_listing_the_auth_refusal_and_the_fixed_words_are_connects(connect_v1):
    _, client, auth = connect_v1
    assert client.get("/v1/models", headers=auth).json() == FC.Completions(FakeFork(), LLM_MECH).models()
    r = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    plain = Server(types.SimpleNamespace(ledger=[], rpc_url=""))
    try:
        code, h, ours = _req(_base(plain) + "/v1/models", "wrong")
    finally:
        plain.stop()
    assert (r.status_code, r.json()) == (code, ours) and BOOT_ID_HEADER in r.headers and BOOT_ID_HEADER in h
    theirs = importlib.import_module("connect.server.completions")
    for name in ("MODEL_PREFIX", "DEFAULT_MODEL", "OWNED_BY", "INVALID_REQUEST", "NOT_CHARGED", "CHARGED"):
        assert getattr(FC, name) == getattr(theirs, name), name
    for name in ("POSSIBLY_CHARGED", "RETRY_HEADER", "CHAT_ROLES", "DO_NOT_RESEND", "UNWORDED_FAILURE", "CHAT_TOOL"):
        assert getattr(FC, name) == getattr(theirs, name), name
    assert FC.MAX_KEY_CHARS == theirs.MAX_IDEMPOTENCY_KEY_CHARS
    assert IDEMPOTENCY_HEADER.lower() == theirs.IDEMPOTENCY_HEADER
    assert BOOT_ID_HEADER == importlib.import_module("connect.server.boot_id").BOOT_ID_HEADER
    texts = importlib.import_module("connect.texts")
    assert LOST_RESPONSE == texts.LOST_RESPONSE == CI.package().LOST_RESPONSE  # what the 504 says, on every transport


def test_connects_test_interface_answers_a_paid_completion_with_no_mech_and_no_cost(connect_v1):
    """Why the fork answers the model path itself: through the test interface, Connect's own route pays the scripted
    chat mech but names no mech and no cost (the scripted report carries neither), and the agent counts a call with
    no cost and no mech as the rest of its model budget. The fork answers the mech it paid and a cost of 0."""
    app, _, _ = connect_v1
    app.set_prepaid(1000)
    status, out, _ = _connects(connect_v1, {"model": "chat", "messages": USER}, "paid-1")
    assert status == 200 and out["choices"][0]["message"]["content"] == "hello" and out["connect"]["payment"] == 7
    assert out["connect"]["mech"] is None and out["usage"] == {"cost": None} and app.prepaid("gnosis") == 993
    status, out, _ = _connects(connect_v1, {"model": f"chat@{LLM_MECH}", "messages": USER})
    assert (status, out["error"]["code"]) == (404, "model_not_found")  # it serves `chat@<chain>` alone


def test_a_body_that_isnt_an_object_and_text_parts_are_read_as_connect_reads_them():
    c = FC.Completions(FakeFork(_delivered()), LLM_MECH)
    assert c.answer(["x"], "k")[1]["error"]["code"] == "invalid-body"
    parts = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}, {"role": "assistant", "content": None}]
    assert c.answer({"messages": parts}, "k2")[0] == 200


def test_an_idempotency_key_replays_its_request_and_refuses_other_messages():
    fork = FakeFork(_delivered())
    c = FC.Completions(fork, LLM_MECH)
    first = c.answer({"messages": USER}, "k1")
    again = c.answer({"messages": USER}, "k1")  # the same request id: Connect's replay answers it
    assert first[0] == again[0] == 200 and fork.calls[0][1]["request_id"] == fork.calls[1][1]["request_id"]
    status, out, headers = c.answer({"messages": [{"role": "user", "content": "other"}]}, "k1")
    assert (status, out["error"]["code"], out["error"]["type"]) == (400, "idempotency-key-reused", FC.NOT_CHARGED)
    assert headers == {"x-should-retry": "false"} and len(fork.calls) == 2


def test_the_error_answers_say_whether_anything_was_paid():
    status, out, headers = _ask(FakeFork(raises=ToolError("the mech marketplace is unavailable")))
    assert (status, out["error"]["type"], out["error"]["code"]) == (502, FC.NOT_CHARGED, "mech-not-sent")
    assert headers == {"x-should-retry": "true"} and "unavailable" in out["error"]["message"]
    status, out, headers = _ask(FakeFork(raises=Timeoutish()))  # it went through and its answer was lost
    assert (status, out, headers) == (504, {"detail": LOST_RESPONSE}, {})
    status, out, headers = _ask(FakeFork(raises=RuntimeError("provider 503")))
    assert (status, out["error"]["type"], out["error"]["code"]) == (424, FC.POSSIBLY_CHARGED, "connect-failed")
    assert headers == {"x-should-retry": "false"} and out["error"]["connect"]["request_id"] == "chatcmpl-k1"
    assert "provider 503" not in out["error"]["message"]  # Connect's words, never the cause's
    for answer in ({"payment": 7}, {"payment": 7, "delivery_results": {"r": {"result": {"p_yes": 1}}}}):
        status, out, headers = _ask(FakeFork(answer))
        assert (status, out["error"]["type"], out["error"]["code"]) == (424, FC.CHARGED, "mech-answer-unusable")
        assert out["error"]["payment"] == 7 and headers == {"x-should-retry": "false"}
    status, out, _ = _ask(FakeFork({"payment": 7, "delivery_results": ["not a dict"]}))
    assert out["error"]["code"] == "mech-answer-unusable"


def test_message_problems_name_what_the_chat_tool_cant_serve():
    assert FC.message_problem({"role": "user", "content": "x"}) is None
    assert "role must be one of" in FC.message_problem({"content": "x"})
    assert "string or a list of text parts" in FC.message_problem({"role": "user", "content": 3})


# ---- on the fork: Connect's own mech flow behind the endpoint --------------------------------------------------
@pytest.fixture(scope="module")
def gnosis():
    env = ChainEnv("gnosis")
    yield env
    env.stop()


@pytest.mark.fork
@pytest.mark.skipif(shutil.which("anvil") is None, reason="needs Foundry's anvil")
def test_a_completion_over_http_is_a_model_call_and_a_resend_pays_nothing_more(gnosis):
    gnosis.fresh()
    gnosis.fork.set_balance(gnosis.safe, 10**19)
    fc = gnosis.connect()
    try:
        seen = []
        fc.s.llm_backend = lambda msgs: (seen.append(msgs), "DONE: ok")[1]
        fc.s.prepaid = fc.s.mech_amount(5000)
        base, key = _base(fc), {"Idempotency-Key": "agent-key-1"}
        code, h, models = _req(base + "/v1/models", fc.token)
        assert code == 200 and models["data"][0]["id"] == "chat@gnosis" and h[BOOT_ID_HEADER] == fc.boot_id
        body = {"model": f"chat@{LLM_MECH}", "messages": USER}
        code, h, out = _req(base + "/v1/chat/completions", fc.token, body, key)
        assert code == 200 and out["choices"][0]["message"]["content"] == "DONE: ok" and h[BOOT_ID_HEADER] == fc.boot_id
        assert seen == [USER] and [e["kind"] for e in fc.s.ledger] == ["model_call"]
        assert out["connect"]["payment"] == fc.s.ledger[0]["payment"] > 0
        prepaid = fc.s.prepaid
        code, _, again = _req(base + "/v1/chat/completions", fc.token, body, key)  # a resend under the same key
        assert code == 200 and again["choices"] == out["choices"] and seen == [USER]  # answered from the first
        assert [e["kind"] for e in fc.s.ledger] == ["model_call"] and fc.s.prepaid == prepaid  # nothing paid again
    finally:
        fc.stop()

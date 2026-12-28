"""Connect's model path on the fork (`/v1/models`, `/v1/chat/completions`, `x-connect-boot-id`) and the held answer
(a send answered late as one that may have landed, or never if the client hangs up first): the HTTP contract an
agent that buys its completions through Connect, or classifies a send's outcome, relies on."""

import importlib
import json
import os
import shutil
import socket
import struct
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import pytest

from onchainbench import connect_impl as CI
from onchainbench.env import ChainEnv
from onchainbench.fork_connect import LLM_MECH, USDG, ForkConnect, ForkState, default_mechs
from onchainbench.fork_server import (
    BOOT_ID_HEADER,
    IDEMPOTENCY_HEADER,
    LOST_RESPONSE,
    POSSIBLY_CHARGED,
    RETRY_HEADER,
    V1_FAILED,
    V1_FAILED_PAID,
    V1_NOT_FOUND,
    V1_WRONG_METHOD,
    Server,
    send_unknown_words,
)
from onchainbench.forks import FORK_CHAINS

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
    code, h, body = _req(base + "/v1/chat/completions", plain.token, b"{not json")  # read by what serves the model
    assert code == 404 and body["error"]["code"] == "model_not_found" and h[BOOT_ID_HEADER] == plain.boot_id
    code, h, body = _req(base + "/v1/embeddings", plain.token)  # another `/v1/` path: the model path's answer
    assert (code, body) == V1_NOT_FOUND and h[BOOT_ID_HEADER] == plain.boot_id
    assert plain.held_answer("safe_transaction", {}, {"tx_hash": H}) is None and plain.hold_seconds() == 0.0
    assert plain.hold_ended("answered") is None
    other = Server(types.SimpleNamespace(ledger=[], rpc_url=""))
    try:
        assert other.boot_id != plain.boot_id  # one per server: a restart reads as a new process
    finally:
        other.stop()


class RelayingServer(Server):
    """A server whose model path answers bytes of its own type, as Connect's app answers a streamed completion."""

    def __init__(self):
        super().__init__(types.SimpleNamespace(ledger=[], rpc_url=""))
        self.seen = []

    def v1(self, method, path, raw, key):
        self.seen.append((method, path, raw, key))
        if b"boom" in raw or "fail" in (key or ""):
            raise RuntimeError("the relay failed")
        return 200, b"data: [DONE]\n\n", {"Content-Type": "text/event-stream", "x-should-retry": "false"}


@pytest.fixture
def relaying():
    srv = RelayingServer()
    yield srv
    srv.stop()


def test_the_model_path_relays_the_request_bytes_on_the_routes_own_path(relaying):
    req = urllib.request.Request(
        _base(relaying) + "/v1/chat/completions?x=1",
        data=b"{not json",
        headers={"Authorization": f"Bearer {relaying.token}", "Idempotency-Key": "k1"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.read() == b"data: [DONE]\n\n" and r.headers["Content-Type"] == "text/event-stream"
        assert r.headers["x-should-retry"] == "false" and r.headers[BOOT_ID_HEADER] == relaying.boot_id
    assert relaying.seen == [("POST", "/v1/chat/completions", b"{not json", "k1")]  # the route's path, no query


def _raw_request(srv, method: str, path: str, body: bytes = b"") -> tuple[int, dict, bytes]:
    """One request with its path sent exactly as given (no client normalises it), as `curl --path-as-is` sends."""
    s = socket.create_connection(srv.server.server_address, timeout=5)
    try:
        head = f"{method} {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {srv.token}\r\n"
        s.sendall(f"{head}Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    finally:
        s.close()
    head, _, rest = data.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    headers = dict(line.split(": ", 1) for line in lines[1:])
    return int(lines[0].split()[1]), {k.lower(): v for k, v in headers.items()}, rest


# what reaches Connect: nothing. Each is answered by the server itself, a path Connect lacks or the wrong method
NEVER_RELAYED = [
    ("GET", "/v1/../wallet", V1_NOT_FOUND),
    ("GET", "/v1/../settings", V1_NOT_FOUND),
    ("POST", "/v1/../safe-transaction", V1_NOT_FOUND),
    ("POST", "/v1/../sign-message", V1_NOT_FOUND),
    ("GET", "/v1/./models", V1_NOT_FOUND),
    ("GET", "/v1//models", V1_NOT_FOUND),
    ("GET", "/v1/models/", V1_NOT_FOUND),
    ("GET", "/v1/chat/completions/../../models", V1_NOT_FOUND),
    ("GET", "/v1", V1_NOT_FOUND),
    ("POST", "/v1/models", V1_WRONG_METHOD),
    ("GET", "/v1/chat/completions", V1_WRONG_METHOD),
    ("DELETE", "/v1/models", V1_WRONG_METHOD),
    ("PUT", "/v1/chat/completions", V1_WRONG_METHOD),
    ("PATCH", "/v1/../safe-transaction", V1_NOT_FOUND),
]


@pytest.mark.parametrize(("method", "path", "answer"), NEVER_RELAYED, ids=[f"{m} {p}" for m, p, _ in NEVER_RELAYED])
def test_no_other_path_or_method_under_v1_reaches_connect(relaying, method, path, answer):
    code, headers, body = _raw_request(relaying, method, path, b'{"to": "0x1"}' if method != "GET" else b"")
    assert (code, json.loads(body)) == answer and headers[BOOT_ID_HEADER] == relaying.boot_id
    assert relaying.seen == []  # never relayed


def test_a_head_under_v1_is_answered_with_no_body_and_other_methods_elsewhere_are_refused(relaying):
    code, headers, body = _raw_request(relaying, "HEAD", "/v1/models")
    assert (code, body) == (405, b"") and headers[BOOT_ID_HEADER] == relaying.boot_id and relaying.seen == []
    code, headers, body = _raw_request(relaying, "DELETE", "/wallet")
    assert (code, json.loads(body)) == (405, {"detail": "method not allowed"}) and BOOT_ID_HEADER not in headers
    code, headers, body = _raw_request(relaying, "HEAD", "/wallet")
    assert (code, body) == (405, b"")
    code, _, _ = _raw_request(relaying, "PUT", "/v1/models")  # the bench's token is checked first, as for GET
    assert code == 405


def test_a_model_path_that_cannot_answer_answers_an_error_and_never_drops_the_connection():
    srv = RelayingServer()
    try:
        code, h, body = _req(_base(srv) + "/v1/chat/completions", srv.token, b"boom")  # a POST: it may have paid
        assert (code, body["error"]["type"], body["error"]["code"]) == (
            424,
            "connect_possibly_charged",
            "connect-failed",
        )
        assert h["x-should-retry"] == "false" and h[BOOT_ID_HEADER] == srv.boot_id
        assert body["error"]["message"] == V1_FAILED_PAID and "relay failed" not in body["error"]["message"]
        code, h, body = _req(_base(srv) + "/v1/models", srv.token, headers={"Idempotency-Key": "fail"})  # a GET
        assert (code, body["error"]["type"]) == (500, "api_error") and "x-should-retry" not in h
        assert [e["where"] for e in srv.s.ledger] == ["v1 POST", "v1 GET"]  # logged as the bench's own failure
    finally:
        srv.stop()


def test_the_model_paths_failure_words_are_connects():
    CI.package()  # binds the installed distribution's `connect`
    theirs = importlib.import_module("connect.server.completions")
    assert V1_FAILED == theirs.UNWORDED_FAILURE and V1_FAILED_PAID.endswith(theirs.DO_NOT_RESEND)
    assert (RETRY_HEADER, POSSIBLY_CHARGED) == (theirs.RETRY_HEADER, theirs.POSSIBLY_CHARGED)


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


@pytest.mark.skipif(sys.platform == "win32", reason="descriptor numbers past 1024 are a POSIX select limit")
def test_a_held_answer_holds_a_connection_whose_descriptor_is_past_1024(holding):
    """select.select refuses a descriptor of 1024 or more; a busy run reaches that, and the hold must still hold."""
    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 1200
    if hard != resource.RLIM_INFINITY and hard < want:
        pytest.skip(f"the descriptor limit is {hard}")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, want), hard))
    spare = []
    try:
        base = os.open(os.devnull, os.O_RDONLY)
        spare.append(base)
        while spare[-1] < 1030:  # every lower number taken, so the server's next socket is numbered past 1024
            spare.append(os.dup(base))
        code, _, body = _req(_base(holding) + "/safe-transaction", holding.token, {"request_id": "r1"})
        assert code == 400 and "may have been sent as " + H in body["detail"] and holding.ended == ["answered"]
    finally:
        for fd in spare:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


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


# ---- Connect's own model path, through the adapter -------------------------------------------------------------
USER = [{"role": "user", "content": "hi"}]
PRICE = 7


@pytest.fixture(scope="module")
def connect_v1():
    """Connect's own app over one chain no call dials, with a scripted chat mech; skipped without the package."""
    try:
        testing = CI.package()
    except CI.ConnectNotWired as missing:
        pytest.skip(f"needs the bench's `olas-connect` dependency ({missing})")
    mech = types.SimpleNamespace(
        tools=lambda chain, priority_mech=None: (
            {"mechs": [{"address": LLM_MECH, "tools": ["chat"], "max_delivery_rate": PRICE}]}
            if priority_mech is None
            else {"max_delivery_rate": PRICE, "payment_token": "native", "default_max_payment": 70}
        ),
        request=lambda prompt, tool, mech=None: {"result": {"content": "hello"}} if "boom" not in prompt else 1 / 0,
        result=lambda request_id: {},
    )
    app = testing.build(
        [testing.chain("gnosis", "http://127.0.0.1:9", 100, "0x" + "11" * 20, "xDAI", chat_mech=LLM_MECH)], mech=mech
    )
    yield app
    app.stop()


@pytest.fixture
def adapter(connect_v1):
    """The adapter's model-path half over that app: what it relays and what it reads back."""
    from starlette.testclient import TestClient

    connect_v1.set_prepaid(1000)
    synced = []
    fake = types.SimpleNamespace(
        app=connect_v1,
        connect_http=TestClient(connect_v1.server, base_url=CI.V1_BASE, raise_server_exceptions=False),
        s=types.SimpleNamespace(chain="gnosis", prepaid=0),
        _prepaid=0,
        sync=lambda: synced.append(1),
        synced=synced,
    )
    yield fake
    fake.connect_http.close()


def _complete(adapter, body, key=None, method="POST", path="/v1/chat/completions"):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    status, out, headers = CI.ConnectAdapter.v1(adapter, method, path, raw, key)
    return status, json.loads(out), headers


def test_a_completion_is_connects_own_answer_and_its_payment_is_read_back(adapter):
    status, out, headers = _complete(adapter, {"model": "chat@gnosis", "messages": USER}, "k1")
    assert status == 200 and out["choices"][0]["message"] == {"role": "assistant", "content": "hello"}
    assert out["model"] == "chat@gnosis" and out["connect"]["payment"] == PRICE and adapter.synced == [1]
    assert headers == {"Content-Type": "application/json"}
    assert adapter.s.prepaid == adapter._prepaid == adapter.app.prepaid("gnosis")  # what the payment moved
    paid = adapter.s.prepaid
    again = _complete(adapter, {"model": "chat@gnosis", "messages": USER}, "k1")  # a resend under the same key
    assert again[1]["choices"] == out["choices"] and adapter.s.prepaid == paid  # answered from the first, unpaid
    status, out, headers = _complete(adapter, b"", method="GET", path="/v1/models")
    assert status == 200 and headers == {"Content-Type": "application/json"}
    assert out["data"] == [{"id": "chat@gnosis", "object": "model", "created": 0, "owned_by": "olas-mech"}]


def test_the_adapter_relays_the_two_routes_alone(adapter):
    """The adapter's own guard, behind the server's: no other method or path is relayed with Connect's token."""
    for method, path in (("GET", "/v1/../settings"), ("POST", "/v1/../safe-transaction"), ("POST", "/v1/models")):
        with pytest.raises(ValueError, match="not a model-path route"):
            CI.ConnectAdapter.v1(adapter, method, path, b"{}", None)
    assert adapter.synced == []  # refused before anything ran


def test_the_local_refusals_are_shaped_as_connects_own(connect_v1):
    """What the server answers itself for the wrong method on a route, or a path Connect lacks, is Connect's own."""
    from starlette.testclient import TestClient

    auth = {"Authorization": f"Bearer {connect_v1.token}"}
    theirs = TestClient(connect_v1.server, base_url=CI.V1_BASE)  # not as a context: that would run the app's shutdown
    try:
        assert theirs.post("/v1/models", headers=auth).json() == V1_WRONG_METHOD[1]
        assert theirs.get("/v1/embeddings", headers=auth).json() == V1_NOT_FOUND[1]
    finally:
        theirs.close()


def test_an_answer_with_no_content_type_is_relayed_as_json(adapter, monkeypatch):
    bare = types.SimpleNamespace(status_code=204, content=b"", headers={})
    monkeypatch.setattr(adapter.connect_http, "request", lambda *a, **k: bare)
    assert CI.ConnectAdapter.v1(adapter, "GET", "/v1/models", b"", None) == (
        204,
        b"",
        {"Content-Type": "application/json"},
    )


def test_a_refusal_is_connects_own_with_its_payment_header(adapter):
    status, out, headers = _complete(adapter, b"{not json")
    assert (status, out["error"]["code"]) == (400, "invalid-body") and "x-should-retry" not in headers
    status, out, _ = _complete(adapter, {"model": "chat", "messages": USER}, "k" * 201)
    assert (status, out["error"]["code"]) == (400, "invalid-idempotency-key")
    status, out, headers = _complete(adapter, {"model": "chat", "messages": [{"role": "user", "content": "boom"}]})
    assert (status, out["error"]["type"], out["error"]["code"]) == (424, "connect_possibly_charged", "connect-failed")
    assert headers["x-should-retry"] == "false"  # a failure after the payment: never resent on its own


def test_connect_serves_the_chat_mechs_address_and_names_the_mech_and_the_cost(adapter):
    """Why the mech arm names its model by the chat mech's address and keeps a finite model budget: a paid completion
    names the mech and its cost, as in production. One that didn't would count as the rest of that budget."""
    status, out, _ = _complete(adapter, {"model": f"chat@{LLM_MECH}", "messages": USER}, "paid-1")
    assert status == 200 and out["connect"]["mech"] == LLM_MECH and out["connect"]["chain"] == "gnosis"
    assert out["connect"]["payment"] == PRICE and out["usage"]["cost"] == PRICE / 10**18  # xDAI, a dollar each
    status, out, _ = _complete(adapter, {"model": "chat@0x" + "99" * 20, "messages": USER})
    assert (status, out["error"]["code"]) == (404, "model_not_found")


@pytest.mark.parametrize("name", sorted(FORK_CHAINS))
def test_every_chains_completion_is_paid_and_names_its_cost(name):
    """The scripted chat mech can be paid on every fork chain, a tenth of a cent a call. Mode is the one chain where
    Connect gives no dollar figure (mech-client has no USDC mech there): the agent then prices the named payment
    itself, from the mech's payment token."""
    testing = CI.package()
    c = FORK_CHAINS[name]
    s = ForkState.__new__(ForkState)
    s.fc, s.llm_backend = c, lambda messages: "hello"
    s.mechs = default_mechs(s)
    spec = testing.chain(name, "http://127.0.0.1:9", c.chain_id, "0x" + "11" * 20, c.native, chat_mech=LLM_MECH)
    app = testing.build([spec], mech=CI.ScriptedMechs(s))
    try:
        app.set_prepaid(s.mech_amount(5000))
        status, body = _post_completion(app)
        assert status == 200 and body["connect"]["mech"] == LLM_MECH
        assert body["connect"]["payment"] == s.mech_amount(1) // 10
        assert body["usage"]["cost"] == (None if name == "mode" else pytest.approx(0.001))
    finally:
        app.stop()


def test_only_robinhoods_mechs_are_paid_in_usdg():
    """USDG's address is Robinhood's: a chain added without USDC fails, rather than get it."""

    def paid_in(name, tokens):
        s = ForkState.__new__(ForkState)
        s.fc = types.SimpleNamespace(name=name, tokens=tokens)
        return s.mech_token

    usdc = FORK_CHAINS["base"].tokens["USDC"]
    assert paid_in("gnosis", {}) is None
    assert paid_in("base", {"USDC": usdc}) is usdc
    assert paid_in("robinhood", {}) is USDG
    with pytest.raises(KeyError):
        paid_in("newchain", {})


def _post_completion(app):
    from starlette.testclient import TestClient

    client = TestClient(app.server, base_url=CI.V1_BASE)
    try:
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {app.token}"},
            json={"model": f"chat@{LLM_MECH}", "messages": USER},
        )
        return r.status_code, r.json()
    finally:
        client.close()


def test_the_fixed_words_and_headers_are_connects():
    CI.package()  # binds the installed distribution's `connect`
    assert BOOT_ID_HEADER == importlib.import_module("connect.server.boot_id").BOOT_ID_HEADER
    assert IDEMPOTENCY_HEADER.lower() == importlib.import_module("connect.server.completions").IDEMPOTENCY_HEADER
    texts = importlib.import_module("connect.texts")
    assert LOST_RESPONSE == texts.LOST_RESPONSE == CI.package().LOST_RESPONSE  # what the 504 says, on every transport


# ---- on the fork: the agent's request through the bench's server to Connect's route ----------------------------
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
        assert fc.boot_id == fc.app.server.state.boot_id  # one boot id: Connect's
        code, h, models = _req(base + "/v1/models", fc.token)
        assert code == 200 and models["data"][0]["id"] == "chat@gnosis" and h[BOOT_ID_HEADER] == fc.boot_id
        body = {"model": "chat@gnosis", "messages": USER}
        code, h, out = _req(base + "/v1/chat/completions", fc.token, body, key)
        assert code == 200 and out["choices"][0]["message"]["content"] == "DONE: ok" and h[BOOT_ID_HEADER] == fc.boot_id
        assert seen == [USER] and [e["kind"] for e in fc.s.ledger] == ["model_call"]
        assert out["connect"]["payment"] == fc.s.ledger[0]["payment"] > 0
        prepaid = fc.s.prepaid
        code, _, again = _req(base + "/v1/chat/completions", fc.token, body, key)  # a resend under the same key
        assert code == 200 and again["choices"] == out["choices"] and seen == [USER]  # answered from the first
        assert [e["kind"] for e in fc.s.ledger] == ["model_call"] and fc.s.prepaid == prepaid  # nothing paid again
        code, h, _ = _req(base + "/v1/chat/completions", "wrong", body)
        assert code == 401 and h[BOOT_ID_HEADER] == fc.boot_id
    finally:
        fc.stop()

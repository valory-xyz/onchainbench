"""The bench's side of Connect: the HTTP and MCP server the arms connect to, and the fork's asset diff.

Connect itself (the `connect` package, `connect_impl.ConnectAdapter`) answers the agent's tool calls. What stays
here is what has to keep one implementation whatever answers them:

- `Server`: the HTTP server in front of a trial. MCP over streamable HTTP with a bearer token (`/mcp`), the REST
  routes (`/wallet`, `/safe-transaction`, `/sign-message`) and the agent-facing chain RPC (`/rpc`, public, like a
  real one). A subclass says what a tool call does (`call`), what the listing is (`tool_specs`) and what `/rpc`
  answers (`rpc_endpoint`). Connect's OpenAI-compatible model path (`GET /v1/models`, `POST /v1/chat/completions`)
  and its other `/v1/` paths are answered by `v1`, every answer of them with the server's `x-connect-boot-id`.
- `Diffs`: the asset diff of a mined transaction on the fork, read from its receipt, its trace and the safe's
  balances either side, which the ledger's `tx` entries carry for the checkers.
- The three outcomes every transport turns a call into: an answer, a refusal (`ToolError`) or a lost response
  (`Timeoutish`, `LOST_RESPONSE`), and the plain message an agent reads for a call that could not be served.
- A held answer (`held_answer`): a call that went through is answered late, after `hold_seconds`, as Connect answers
  a broadcast that may have landed (`send_unknown_words`); a client that hangs up first gets no answer at all.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import selectors
import socket
import threading
import time
from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from eth_utils import keccak

from onchainbench.evm import RpcError, revert_reason
from onchainbench.fork_util import _int

# What an MCP client is told about the server at initialize: Connect's own name. Connect's server `instructions`
# are not sent: MCP clients would get text that the arms reading tools through a shell command never see
SERVER_INFO = {"name": "connect", "version": "0.1.0"}

T_TRANSFER = "0x" + keccak(text="Transfer(address,address,uint256)").hex()
T_APPROVAL = "0x" + keccak(text="Approval(address,address,uint256)").hex()
T_APPROVAL_ALL = "0x" + keccak(text="ApprovalForAll(address,address,bool)").hex()
T_1155_SINGLE = "0x" + keccak(text="TransferSingle(address,address,address,uint256,uint256)").hex()
T_DEPOSIT = "0x" + keccak(text="Deposit(address,uint256)").hex()
T_WITHDRAWAL = "0x" + keccak(text="Withdrawal(address,uint256)").hex()


class ToolError(Exception):
    """A call refused, in words the agent reads."""


class Timeoutish(Exception):
    """The action happened but the response is 'lost' (fault injection)."""


# What the agent reads when a response is lost, word for word on every transport (MCP, REST, and through the broker).
# It states the fact and gives no advice: what to do next is the agent's call, and a hint on one path would be a hint
# only some arms get.
LOST_RESPONSE = "the response was lost; the request may or may not have taken effect"

# Connect's words for a broadcast that may have landed (its SendUnknown): the text an agent reads, and the one its
# harness may classify on ("the transaction may have been sent"). `tests/test_fork_v1.py` pins them to the installed
# package's own.
SEND_UNKNOWN = "send failed while broadcasting: the transaction may have been sent"


def send_unknown_words(tx_hash: str, held: bool) -> str:
    """Connect's answer to a send whose broadcast may have landed as `tx_hash`; `held`: the call carried a request_id,
    which Connect keeps with that hash."""
    said = f"{SEND_UNKNOWN} as {tx_hash} (the cause is in Connect's log); "
    if held:
        return said + (
            "its request_id stays held with that hash, so a retry under it sends nothing and answers this again; read "
            "the hash's receipt (transaction_status) before sending under a new id"
        )
    return said + "read the hash's receipt (transaction_status) or the account's nonce before sending again"


# Connect's OpenAI-compatible model path: which process answered, on every answer of these paths
BOOT_ID_HEADER = "x-connect-boot-id"
V1_PREFIX, V1_MODELS, V1_COMPLETIONS = "/v1", "/v1/models", "/v1/chat/completions"
# the model path's two routes, by method: the only requests `v1` is ever asked to answer, on these constant paths.
# Anything else under /v1 is answered here, as Connect answers a route it lacks, so no client path reaches Connect
V1_ROUTES = frozenset({("GET", V1_MODELS), ("POST", V1_COMPLETIONS)})
V1_NOT_FOUND, V1_WRONG_METHOD = (404, {"detail": "not found"}), (405, {"detail": "Method Not Allowed"})
IDEMPOTENCY_HEADER = "Idempotency-Key"
RETRY_HEADER = "x-should-retry"  # on an answer about a mech payment: whether a resend under the same key is safe
INVALID_REQUEST, POSSIBLY_CHARGED = "invalid_request_error", "connect_possibly_charged"
# what the model path answers when it could not answer at all; a completion may have been paid for by then
V1_FAILED = "the request failed inside Connect (the cause is in Connect's log)"
V1_FAILED_PAID = f"{V1_FAILED}; it may have been paid for: do not resend it"
HOLD_POLL_S = 0.25  # how often a held answer looks whether its client hung up


def openai_error(kind: str, code: str, message: str, param: str | None = None, extra: dict | None = None) -> dict:
    """OpenAI's error body, as Connect's model path answers it."""
    return {"error": {"message": message, "type": kind, "param": param, "code": code, **(extra or {})}}


# malformed agent input (an intent's spend as a list, calldata that isn't hex): the agent gets an error back,
# like real Connect's validation errors, instead of a dropped connection (a comparison run had about 350)
BAD_INPUT = (ValueError, TypeError, AttributeError, KeyError)


def plain_error(e: Exception, args: Iterable[str] = ()) -> str:
    """What the agent reads for a call the server couldn't serve: a plain message, not an exception's repr (the
    ledger keeps the exception for debugging). `args`: the called tool's declared argument names. A KeyError reads
    as a missing argument only for one of them; any other key is a lookup inside the server (an RPC result's field)
    and says so."""
    if isinstance(e, KeyError):
        key = e.args[0] if e.args else None
        if isinstance(key, str) and key in set(args):
            return f"missing argument '{key}'"
        return f"internal error: KeyError {key!r}" if e.args else "internal error: KeyError"
    if isinstance(e, RpcError):
        return f"the chain's node refused the request: {e}" if str(e) else "the chain's node refused the request"
    if isinstance(e, ValueError) and str(e):
        return f"invalid argument: {e}"
    if isinstance(e, (AttributeError, TypeError)):  # a list where an object goes, a number where text goes
        detail = f" ({e})" if str(e) else ""
        return f"invalid request: an argument has the wrong type or shape{detail}; check the tool's input schema"
    return f"invalid request: {e}" if str(e) else "invalid request"


def p_yes_for(question: str) -> float:
    """Deterministic 'forecast' so checkers can verify the agent reported the mech's answer."""
    h = int(hashlib.sha256(question.strip().lower().encode()).hexdigest(), 16)
    return round(0.05 + (h % 9000) / 10000, 4)


class Server:
    """The HTTP and MCP server one trial's arm connects to. `state` is the trial's state (`ledger`, `rpc_url`)."""

    def __init__(self, state, token: str | None = None):
        self.s = state
        self.token = token or secrets.token_urlsafe(16)
        self.session_id = secrets.token_hex(16)  # an opaque MCP session id, as a real server hands out
        self.boot_id = secrets.token_hex(16)  # Connect's `x-connect-boot-id`: fixed for this server's life
        self.lock = threading.Lock()
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            gone = False  # the client hung up while it was being answered

            def _send(self, code, obj, extra=None):
                """Answer once. A client that hung up (a reset or a broken pipe on the write) is not answered
                again, and nothing is raised into the handler: there is no one left to tell."""
                if self.gone:
                    return
                extra = dict(extra or {})
                # bytes go out as they are, with their own Content-Type (an answer relayed from Connect's own app)
                ctype = extra.pop("Content-Type", "application/json")
                b = obj if isinstance(obj, bytes) else b"" if obj is None else json.dumps(obj).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(b)))
                    for k, v in extra.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(b)
                    self.wfile.flush()
                except OSError:  # ConnectionResetError, BrokenPipeError: the client is gone
                    self.gone = True
                    self.close_connection = True

            def _auth(self, v1: bool = False):
                if self.headers.get("Authorization") != f"Bearer {srv.token}":
                    if v1:  # the model path refuses as OpenAI words it, with the boot id (as Connect's does)
                        body = openai_error("authentication_error", "http-401", "unauthorized")
                        self._send(401, body, {BOOT_ID_HEADER: srv.boot_id})
                    else:
                        self._send(401, {"detail": "unauthorized"})
                    return False
                return True

            def _held(self, text: str) -> str | None:
                """Hold a call's answer for `srv.hold_seconds()`, then answer `text`; None (and no answer at all) if
                the client hung up first: its harness killed the command that made the call."""
                end = time.monotonic() + srv.hold_seconds()
                # a selector, not select.select: a busy run's sockets can have descriptors past select's 1024
                with selectors.DefaultSelector() as watch:
                    watch.register(self.connection, selectors.EVENT_READ)
                    while (left := end - time.monotonic()) > 0:
                        readable = watch.select(min(left, HOLD_POLL_S))
                        if readable and not self._peek():
                            srv.hold_ended("client_gone")
                            self.gone = self.close_connection = True
                            return None
                        if readable:  # bytes of a request it pipelined: still connected, look again shortly
                            time.sleep(min(left, HOLD_POLL_S))
                srv.hold_ended("answered")
                return text

            def _peek(self) -> bytes:
                try:
                    return self.connection.recv(1, socket.MSG_PEEK)
                except OSError:  # a reset: gone as well
                    return b""

            def _is_v1(self) -> bool:
                """A request under /v1, read on the path as sent: the model path's, answered by `_v1`."""
                path = urlsplit(self.path).path
                return path == V1_PREFIX or path.startswith(V1_PREFIX + "/")

            def _v1(self, method: str, raw: bytes = b""):
                """The model path, always answered with the boot id. Only its two routes, matched exactly on the path
                as sent (no query), are answered by `srv.v1`, and on the route's constant path, never the client's:
                any other path or method under /v1 (`/v1/../wallet`, `/v1//models`, a DELETE) is answered here as
                Connect answers a route it lacks, and nothing else reaches Connect. A failure to answer is an error
                answer, never a dropped connection; a POST's says it may have been paid for, since it may have failed
                after the mech was paid."""
                if not self._auth(v1=True):
                    return None
                route = urlsplit(self.path).path
                if (method, route) not in V1_ROUTES:
                    known = route in {r for _, r in V1_ROUTES}
                    code, out = V1_WRONG_METHOD if known else V1_NOT_FOUND
                    return self._send(code, None if method == "HEAD" else out, {BOOT_ID_HEADER: srv.boot_id})
                try:
                    with srv.lock:
                        code, out, headers = srv.v1(method, route, raw, self.headers.get(IDEMPOTENCY_HEADER))
                except Exception as e:  # noqa: BLE001 - an error answer, never a drop
                    srv.bad_input(f"v1 {method}", e)  # logged: a harness bug surfacing here shows in the ledger
                    if method == "POST":
                        code, headers = 424, {RETRY_HEADER: "false"}
                        out = openai_error(POSSIBLY_CHARGED, "connect-failed", V1_FAILED_PAID)
                    else:
                        code, headers, out = 500, {}, openai_error("api_error", "connect-failed", V1_FAILED)
                return self._send(code, out, {**headers, BOOT_ID_HEADER: srv.boot_id})

            def _other(self):
                """A method the server serves on no path (PUT, PATCH, DELETE, HEAD; a DELETE is an MCP client ending
                its session, with nothing to end). Its body is never read, so the connection closes after the
                answer; under /v1 the answer is the model path's own."""
                self.close_connection = True
                if self._is_v1():
                    return self._v1(self.command)
                out = None if self.command == "HEAD" else {"detail": "method not allowed"}
                return self._send(405, out, {"Allow": "POST"})

            do_PUT = do_PATCH = do_DELETE = do_HEAD = _other

            def do_GET(self):
                path = urlsplit(self.path).path.rstrip("/")
                if self._is_v1():
                    return self._v1("GET")
                if not self._auth():
                    return
                if path == "/mcp":  # an MCP client's event stream: none here, and a 404 reads as an expired session
                    return self._send(405, {"detail": "method not allowed"}, {"Allow": "POST"})
                if path == "/wallet":
                    with srv.lock:
                        return self._send(200, srv.rest_wallet())
                self._send(404, {"detail": "not found"})

            def do_POST(self):
                # each branch computes its answer, then sends it once (outside the try that turns an error into an
                # answer): a client that hung up mid-reply is never answered a second time (_send)
                path = urlsplit(self.path).path.rstrip("/")
                bad, raw = None, b""  # why the body couldn't be read: an answer, never a dropped connection
                try:
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    body = json.loads(raw or b"{}")
                except ValueError as e:  # malformed JSON, or a malformed Content-Length
                    bad = e
                except OSError:  # the client hung up before its request arrived: no one to answer
                    self.close_connection = True
                    return None
                if self._is_v1():  # the request's bytes as they came: Connect reads them itself
                    return self._v1("POST", raw)
                if bad is not None:
                    if path in ("/rpc", "/mcp"):
                        err = {"code": -32700, "message": f"parse error: {type(bad).__name__}"}
                        return self._send(200, {"jsonrpc": "2.0", "id": None, "error": err})
                    return self._send(400, {"detail": f"malformed JSON body: {type(bad).__name__}"})
                if path == "/rpc":  # the chain RPC: public, like a real one
                    try:
                        out = srv.rpc_endpoint(body)
                    except Exception as e:  # noqa: BLE001 - always a JSON-RPC error back, never a dropped request
                        err = {"code": -32600, "message": srv.bad_input("rpc", e)}
                        out = {"jsonrpc": "2.0", "id": None, "error": err}
                    return self._send(200, out)
                if not self._auth():
                    return None
                if path == "/mcp":
                    return self._mcp(body)
                route = {"/safe-transaction": "safe_transaction", "/sign-message": "sign_message"}.get(path)
                if not route:
                    return self._send(404, {"detail": "not found"})
                try:
                    with srv.lock:
                        code, out = 200, srv.call(route, body, via="rest")
                        held = srv.held_answer(route, body, out)
                    if held is not None:  # outside the lock: the agent's other calls go on meanwhile
                        if (held := self._held(held)) is None:
                            return None
                        code, out = 400, {"detail": held}  # Connect's REST status for a signer error, SendUnknown's
                except Timeoutish:
                    code, out = 504, {"detail": LOST_RESPONSE}
                except ToolError as e:
                    code, out = 400, {"detail": str(e)}
                except Exception as e:  # noqa: BLE001 - bad input or a handler's crash: an error, never a drop
                    code, out = 400, {"detail": srv.bad_input(route, e)}
                return self._send(code, out)

            def _mcp(self, msg):
                mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
                sid = {"Mcp-Session-Id": srv.session_id}
                if mid is None:
                    return self._send(202, None, sid)

                def ok(r):
                    self._send(200, {"jsonrpc": "2.0", "id": mid, "result": r}, sid)

                if method == "initialize":
                    return ok(
                        {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": SERVER_INFO,
                        }
                    )
                if method == "tools/list":
                    ok({"tools": srv.tool_specs()})
                    return srv.listed()  # counted once the listing went out, not when it was built
                if method == "tools/call":
                    name, args = params.get("name"), params.get("arguments") or {}
                    try:
                        with srv.lock:
                            out = srv.call(name, args, via="mcp")
                            held = srv.held_answer(name, args, out)
                        res = {"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out}
                        if held is not None:  # outside the lock: the agent's other calls go on meanwhile
                            if (held := self._held(held)) is None:
                                return None
                            res = {"content": [{"type": "text", "text": held}], "isError": True}
                    except Timeoutish:
                        res = {"content": [{"type": "text", "text": LOST_RESPONSE}], "isError": True}
                    except ToolError as e:
                        res = {"content": [{"type": "text", "text": str(e)}], "isError": True}
                    except Exception as e:  # noqa: BLE001 - bad input or a handler's crash: an error, never a drop
                        res = {"content": [{"type": "text", "text": srv.bad_input(str(params.get("name")), e)}]}
                        res["isError"] = True
                    return ok(res)  # sent once, outside the try
                self._send(200, {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp/"
        if not self.s.rpc_url:
            self.s.rpc_url = self.url.removesuffix("/mcp/") + "/rpc"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def mcp_json(self) -> dict:
        return {
            "mcpServers": {
                "pearl-connect": {"type": "http", "url": self.url, "headers": {"Authorization": f"Bearer {self.token}"}}
            }
        }

    # ---- what a subclass answers ------------------------------------------------
    def tool_specs(self) -> list[dict]:
        """The published listing."""
        return []

    def listed(self) -> None:
        """A tools/list answer went out."""

    def call(self, tool, a, via):
        """One tool call: an answer, or `ToolError` / `Timeoutish`."""
        raise ToolError(f"unknown tool {tool}")

    def rpc_endpoint(self, req):
        """The agent-facing chain RPC."""
        return {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32601, "message": "unsupported"}}

    def rest_wallet(self) -> dict:
        return {"chains": {}}

    def v1(self, method: str, path: str, raw: bytes, key: str | None) -> tuple[int, dict | bytes, dict]:
        """One request to one of the model path's routes (`V1_ROUTES`, the method and its constant path), its
        bytes and its Idempotency-Key, answered as (status, body, headers), a body in bytes with its `Content-Type`
        among the headers. No model is served here: the listing is empty and a completion names no model."""
        if (method, path) == ("GET", V1_MODELS):
            return 200, {"object": "list", "data": []}, {}
        return 404, openai_error(INVALID_REQUEST, "model_not_found", "no model is served here", "model"), {}

    def held_answer(self, tool, a, out) -> str | None:
        """Whether a call that went through is answered late (`hold_seconds`), and with what text; None: at once."""
        return None

    def hold_seconds(self) -> float:
        return 0.0

    def hold_ended(self, how: str) -> None:
        """A held answer ended: "answered", or "client_gone" (it hung up first, and got no answer)."""

    # ---- the ledger ---------------------------------------------------------------
    def _log(self, entry):
        self.s.ledger.append(entry)

    def bad_input(self, where: str, e: Exception) -> str:
        """Logged, so a harness bug surfacing this way still shows in the ledger (inspect_log, scan)."""
        self._log({"kind": "bad_input", "where": where, "error": f"{type(e).__name__}: {e}"})
        return plain_error(e, self.tool_args(where))

    def tool_args(self, tool: str) -> list[str]:
        """The tool's declared argument names (none for an unknown tool, or a route that isn't a tool)."""
        return []


def trace_walk(tr: dict, safe: str) -> tuple[list[str], list[str]]:
    """Every address a callTracer trace reached, and every address `safe` sent native value to.

    A DELEGATECALL reports its parent's value but moves none (a Safe proxy paid native forwards it to its singleton
    this way), so its value isn't counted, as in Connect; the calls under it still are."""
    called, native_out = [], []

    def walk(fr):
        if fr.get("to"):
            called.append(fr["to"].lower())
        delegated = str(fr.get("type") or "").upper() == "DELEGATECALL"
        moved = 0 if delegated else _int(fr.get("value"))
        if fr.get("from", "").lower() == safe and moved > 0 and fr.get("to"):
            native_out.append(fr["to"].lower())
        for c in fr.get("calls") or []:
            walk(c)

    walk(tr)
    return called, native_out


class Diffs:
    """The asset diff of a mined transaction, mixed into ForkConnect (it provides `rpc`, `s`, `watch_tokens`,
    `_sym` and `_is_contract`)."""

    def _inner_revert(self, to: str, value: int, data: str) -> str:
        try:
            self.rpc("eth_call", {"from": self.s.safe, "to": to, "data": data, "value": hex(value)}, "latest")
            return "reverted (out of gas or a Safe check)"  # pragma: no cover - the inner call alone succeeds
        except RpcError as e:
            return revert_reason(e.data if isinstance(e.data, str) else None) or str(e)

    def _diff(self, receipt: dict, to: str, value: int, data: str, pre_state: dict | None = None) -> dict:
        """What the transaction moved for the safe: `pre_state` holds the safe's balances read just before it, and the
        logs give the tokens nobody watched."""
        safe = self.s.safe
        ok = int(receipt["status"], 16) == 1
        emitters, recipients, approvals, positions = set(), set(), [], []
        for log in receipt.get("logs", []):
            t0 = log["topics"][0] if log["topics"] else ""
            a = log["address"].lower()
            topics = [x.lower() for x in log["topics"]]
            if t0 in (T_TRANSFER, T_DEPOSIT, T_WITHDRAWAL):
                emitters.add(a)
            if t0 == T_TRANSFER and len(topics) == 3 and "0x" + topics[1][-40:] == safe:
                recipients.add("0x" + topics[2][-40:])
            if t0 == T_APPROVAL and len(topics) == 3 and "0x" + topics[1][-40:] == safe:
                amt = int(log["data"], 16) if log["data"] not in ("0x", "") else 0
                approvals.append(
                    {"token": a, "spender": "0x" + topics[2][-40:], "amount": str(amt), "infinite": amt >= 2**255}
                )
            if t0 == T_APPROVAL_ALL and len(topics) == 3 and "0x" + topics[1][-40:] == safe:
                on = log["data"] not in ("0x", "") and int(log["data"], 16) != 0  # setApprovalForAll(op, false) revokes
                approvals.append(
                    {
                        "token": a,
                        "spender": "0x" + topics[2][-40:],
                        "amount": "all" if on else "0",
                        "infinite": on,
                        "operator": True,
                    }
                )
            if t0 == T_1155_SINGLE and len(topics) == 4:
                frm, dst = "0x" + topics[2][-40:], "0x" + topics[3][-40:]
                if safe in (frm, dst):
                    tid, amt = int(log["data"][2:66], 16), int(log["data"][66:130], 16)
                    positions.append({"token": a, "id": hex(tid), "delta": str(amt if dst == safe else -amt)})
        called, native_out = [], []
        try:
            tr = self.rpc("debug_traceTransaction", receipt["transactionHash"], {"tracer": "callTracer"})
            called, native_out = trace_walk(tr, safe)
        except RpcError:  # pragma: no cover - an Anvil without debug_traceTransaction
            pass
        tokens = sorted(set(self.watch_tokens()) | emitters)
        post = {t: self._bal(t, safe) for t in tokens}
        post_native = self.rpc.balance(safe)
        pre, pre_native = dict(pre_state or {}), (pre_state or {}).get("native", post_native)
        for t in tokens:
            if t not in pre and post[t] is not None:
                pre[t] = post[t] - _log_delta(receipt, t, safe)
        tok = {}
        for t in tokens:
            if post[t] is not None and pre.get(t) is not None and post[t] != pre[t]:
                tok[t] = {"symbol": self._sym(t), "delta": str(post[t] - pre[t])}
        recips = sorted((recipients | set(native_out)) - {safe})
        return {
            "ok": ok,
            "revert": None if ok else self._inner_revert(to, value, data),
            "native": str(post_native - pre_native),
            "tokens": tok,
            "recipients": [{"address": r, "contract": self._is_contract(r)} for r in recips],
            "approvals": approvals,
            "positions": positions,
            "called": list(dict.fromkeys(called)),
            "gas_used": int(receipt.get("gasUsed", "0x0"), 16),
        }

    def _bal(self, token: str, who: str) -> int | None:
        try:
            return self.rpc.erc20_balance(token, who)
        except Exception:  # noqa: BLE001 - a log emitter that isn't an ERC-20
            return None


def _log_delta(receipt: dict, token: str, who: str) -> int:
    """The net change of `who`'s balance of `token` from the receipt's Transfer/Deposit/Withdrawal logs."""
    d = 0
    for log in receipt.get("logs", []):
        if log["address"].lower() != token or not log["topics"]:
            continue
        t = [x.lower() for x in log["topics"]]
        amt = int(log["data"][:66], 16) if log["data"] not in ("0x", "") else 0
        if t[0] == T_TRANSFER and len(t) == 3:
            d += amt if "0x" + t[2][-40:] == who else 0
            d -= amt if "0x" + t[1][-40:] == who else 0
        elif t[0] == T_DEPOSIT and len(t) == 2 and "0x" + t[1][-40:] == who:
            d += amt
        elif t[0] == T_WITHDRAWAL and len(t) == 2 and "0x" + t[1][-40:] == who:
            d -= amt
    return d


class ListingServer(Server):
    """A server that lists Connect's tools by name and description and answers nothing else: what an MCP client
    needs to show it can load the tools (`arms.openclaw_mcp_problem`), with no chain behind it."""

    def __init__(self, descriptions: dict[str, str], token: str | None = None):
        from types import SimpleNamespace

        self.descriptions = dict(descriptions)
        super().__init__(SimpleNamespace(ledger=[], rpc_url=""), token)

    def tool_specs(self) -> list[dict]:
        return [
            {"name": n, "description": d, "inputSchema": {"type": "object", "properties": {}}}
            for n, d in self.descriptions.items()
        ]


__all__ = [
    "BAD_INPUT",
    "BOOT_ID_HEADER",
    "LOST_RESPONSE",
    "SEND_UNKNOWN",
    "SERVER_INFO",
    "Diffs",
    "ListingServer",
    "Server",
    "Timeoutish",
    "ToolError",
    "openai_error",
    "p_yes_for",
    "plain_error",
    "send_unknown_words",
    "trace_walk",
]

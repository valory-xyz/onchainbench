"""Connect's OpenAI-compatible model path on the fork: `GET /v1/models` and `POST /v1/chat/completions`.

An agent that buys its completions from the chat mech through Connect (olas-ocb-agent's `connect:chat`) reaches them
here. Each completion is one `mech_request` to the fork's chat mech through Connect itself, so the payment, the
prepaid balance and the model-call record are Connect's, as for a mech request over MCP, and the answer comes from
the trial's backing model (`ForkState.llm_backend`). What this adds is Connect's HTTP contract for the path:

- the listing: one model per trial, `chat@<chain>`, which `chat`, the chain's name and the chat mech's address also
  select;
- OpenAI's answer, with Connect's `connect` block (the chain, the mech, the request ids, the payment);
- OpenAI's error body, its `type` saying whether anything was paid (`connect_not_charged`, `connect_charged`,
  `connect_possibly_charged`) and `x-should-retry` on those three;
- the Idempotency-Key: the mech request's id is derived from it, so a resend is answered from the first request
  (Connect's replay) and never paid again; the key reused for other messages is refused.

The answer's `usage.cost` is 0: the fork's mech payment is no money, and the bench prices the backing model itself.

Connect's own route, which its test interface also builds, answers the scripted chat mech with no mech and no cost
in the `connect` block and `usage`, which an agent keeping a model budget has to count as the rest of its budget, and
serves `chat@<chain>` alone, not the chat mech's address. So the fork answers the path itself, and
`tests/test_fork_v1.py` holds every refusal, the listing and the fixed words to Connect's own route, word for word.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from onchainbench.fork_server import LOST_RESPONSE, Timeoutish, ToolError, openai_error

MODEL_PREFIX = "chat@"
DEFAULT_MODEL = "chat"
OWNED_BY = "olas-mech"
CHAT_TOOL = "chat"
INVALID_REQUEST = "invalid_request_error"
NOT_CHARGED, CHARGED, POSSIBLY_CHARGED = "connect_not_charged", "connect_charged", "connect_possibly_charged"
PAYMENT_KINDS = (NOT_CHARGED, CHARGED, POSSIBLY_CHARGED)
RETRY_HEADER = "x-should-retry"
CHAT_ROLES = ("system", "developer", "user", "assistant")
MAX_PROMPT_BYTES = 100_000  # the chat mech's request limit
MAX_KEY_CHARS = 200
DO_NOT_RESEND = "do not resend it"
UNWORDED_FAILURE = "the request failed inside Connect (the cause is in Connect's log)"


class CompletionError(Exception):
    """An error answer: its status, type, code and message; `retry`: a resend under the same key may succeed."""

    def __init__(self, status: int, kind: str, code: str, message: str, param=None, extra=None, retry=False):
        super().__init__(message)
        self.status, self.kind, self.code, self.message = status, kind, code, message
        self.param, self.extra, self.retry = param, dict(extra or {}), retry

    def answer(self) -> tuple[int, dict, dict]:
        headers = {RETRY_HEADER: "true" if self.retry else "false"} if self.kind in PAYMENT_KINDS else {}
        return self.status, openai_error(self.kind, self.code, self.message, self.param, self.extra), headers


def invalid(code: str, message: str, param: str | None = None) -> CompletionError:
    """A refusal of the caller's input, before anything is paid."""
    return CompletionError(400, INVALID_REQUEST, code, message, param)


def body_problem(body: dict) -> tuple[str, str] | None:
    """(the field, what is wrong with it) for a body the request's schema refuses, in the schema's words, as
    Connect's validation names the first field it gets wrong: a string model, a non-empty list of objects."""
    model, messages = body.get("model", ""), body.get("messages")
    if not isinstance(model, str):
        return "model", "Input should be a valid string"
    if "messages" not in body:
        return "messages", "Field required"
    if not isinstance(messages, list):
        return "messages", "Input should be a valid list"
    if not messages:
        return "messages", "List should have at least 1 item after validation, not 0"
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            return f"messages.{i}", "Input should be a valid dictionary"
    return None


def message_problem(message: dict) -> str | None:
    """What the chat tool can't serve in one message, if anything."""
    if message.get("role") not in CHAT_ROLES:
        return f"role must be one of {', '.join(CHAT_ROLES)}"
    if message.get("tool_calls") or message.get("function_call"):
        return "tool calls are not supported: the chat mech answers text only"
    content = message.get("content")
    if content is None or isinstance(content, str):
        return None
    texts = isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in content
    )
    return None if texts else "content must be a string or a list of text parts"


def asks(message: dict) -> bool:
    """A user message with text: something to answer."""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(p["text"] for p in content)
    return message.get("role") == "user" and isinstance(content, str) and bool(content.strip())


class Completions:
    """The model path of one trial's server. `fc` answers tool calls (`call`) and holds the trial's state (`s`)."""

    def __init__(self, fc, mech: str):
        self.fc, self.mech = fc, mech.lower()
        self.keys: dict[str, str] = {}  # Idempotency-Key -> the prompt it was first used for

    @property
    def model_id(self) -> str:
        return f"{MODEL_PREFIX}{self.fc.s.chain}"

    def models(self) -> dict:
        return {
            "object": "list",
            "data": [{"id": self.model_id, "object": "model", "created": 0, "owned_by": OWNED_BY}],
        }

    def served(self, name: str) -> bool:
        wanted = name.strip().lower()
        return wanted in ("", DEFAULT_MODEL) or wanted.removeprefix(MODEL_PREFIX) in (self.fc.s.chain, self.mech)

    def answer(self, body: Any, key: str | None) -> tuple[int, dict, dict]:
        """(status, body, headers) for one request."""
        try:
            return 200, self._complete(body, key), {}
        except Timeoutish:  # the mech request went through and its answer was lost: no answer of the endpoint's
            return 504, {"detail": LOST_RESPONSE}, {}
        except CompletionError as e:
            return e.answer()

    def _checked(self, body: Any, key: str | None) -> tuple[str, str]:
        """(the prompt, the request's name), or a refusal before anything is paid."""
        if key is not None and not (0 < len(key.strip()) <= MAX_KEY_CHARS):
            raise invalid("invalid-idempotency-key", f"Idempotency-Key must be 1 to {MAX_KEY_CHARS} characters")
        if not isinstance(body, dict):
            raise invalid("invalid-body", "the body must be a JSON object")
        if (shape := body_problem(body)) is not None:
            raise invalid("invalid-body", f"{shape[0]}: {shape[1]}", shape[0])
        messages = body["messages"]
        if body.get("n") not in (None, 1):
            raise invalid("n-unsupported", "only one choice is served: send n 1", "n")
        for name in ("tools", "functions"):
            if body.get(name):
                raise invalid(
                    "tools-unsupported", "tool calling is not supported: the chat mech answers text only", name
                )
        model = body.get("model") or ""
        if not self.served(model):
            raise CompletionError(
                404,
                INVALID_REQUEST,
                "model_not_found",
                f"model {model[:80]!r} is not served here (served: {self.model_id})",
                "model",
            )
        for i, m in enumerate(messages):
            if problem := message_problem(m):
                raise invalid("invalid-message", f"messages[{i}]: {problem}", "messages")
        if not any(map(asks, messages)):
            raise invalid("invalid-message", "messages: at least one user message with text is required", "messages")
        prompt = json.dumps(messages, ensure_ascii=False)
        if (size := len(prompt.encode(errors="surrogatepass"))) > MAX_PROMPT_BYTES:
            raise CompletionError(
                400,
                INVALID_REQUEST,
                "context_length_exceeded",
                f"the prompt is {size} bytes, over the chat mech's {MAX_PROMPT_BYTES}-byte limit: not sent, nothing "
                "paid",
                "messages",
            )
        name = key.strip() if key is not None else uuid.uuid4().hex
        if self.keys.setdefault(name, prompt) != prompt:
            raise CompletionError(
                400,
                NOT_CHARGED,
                "idempotency-key-reused",
                "this Idempotency-Key was already used for a different request; this one sent nothing: use a new key",
            )
        return prompt, name

    def _complete(self, body: Any, key: str | None) -> dict:
        prompt, name = self._checked(body, key)
        rid = f"chatcmpl-{name}"
        ids = {"request_id": rid, "idempotency_key": key, "chain": self.fc.s.chain, "mech": self.mech}
        args = {"chain": self.fc.s.chain, "tool": CHAT_TOOL, "prompt": prompt, "priority_mech": self.mech}
        try:
            out = self.fc.call("mech_request", {**args, "request_id": rid}, via="v1")
        except ToolError as e:  # Connect refused it, or the mech wasn't reached: nothing was paid
            raise CompletionError(502, NOT_CHARGED, "mech-not-sent", str(e), retry=True) from e
        except Timeoutish:
            raise
        except Exception as e:  # anything else may have come after the payment
            raise CompletionError(
                424,
                POSSIBLY_CHARGED,
                "connect-failed",
                f"{UNWORDED_FAILURE}; it may have been paid for: {DO_NOT_RESEND}",
                extra={"connect": ids},
            ) from e
        payment = out.get("payment")
        charge = {"request_ids": list(out.get("request_ids") or [rid]), "payment": payment}
        results = out.get("delivery_results") or {}
        first = next(iter(results.values()), None) if isinstance(results, dict) else None
        result = first.get("result") if isinstance(first, dict) else None
        text = result.get("content") if isinstance(result, dict) else None
        if not isinstance(text, str):
            raise CompletionError(
                424,
                CHARGED,
                "mech-answer-unusable",
                f"the mech was paid ({payment} base units) but its delivery holds no completion; {DO_NOT_RESEND}",
                extra={**charge, "connect": ids},
            )
        return {
            "id": f"chatcmpl-{name}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "connect": {"chain": self.fc.s.chain, "mech": self.mech, **charge},
            "usage": {"cost": 0.0},
        }


__all__ = ["CompletionError", "Completions", "message_problem"]

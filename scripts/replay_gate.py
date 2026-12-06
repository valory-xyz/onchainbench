"""Replay a run's gate calls through both Connect implementations and compare the gate's verdicts.

A one-off check, not part of the bench: every simulation, safe send, EOA send and preflight that real agents made in
a run (their ledger entries carry the exact arguments Connect received) is sent again, in order, on a fresh fork of
the same task, once through the bench's own Connect copy and once through the connect package. A call the two answer
differently is a gap in one of them, tied to the exact call that shows it.

    .venv/bin/python scripts/replay_gate.py <dir holding the run's trials.jsonl and trajectories.jsonl> \
        [--tasks a-foo,a-bar] [--limit N] [--workers 4] [--out replay.jsonl]

Each trial's result is appended to `--out` as it finishes, and a rerun skips the trials already there, so a stopped
replay resumes. Trials run interleaved across tasks, so the first results already cover every task. A trial whose
verdicts differ is printed as it lands; the summary is printed at the end.

The run's per-trial Safe and EOA are swapped for the replay's, read from the first `wallet_info` answer in each
trial's trajectory; a trial without one is replayed with its addresses as they were (both sides get the same
arguments, so the comparison stays fair; such calls are only less realistic). A refused send records no value, so
its value is read back from the refusal's own diff. After the first call where one side sends and the other does
not, the two forks differ and the rest of that trial is not compared.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest
from pathlib import Path

from onchainbench import arms as A
from onchainbench.connect_impl import BENCH, CONNECT
from onchainbench.env import Envs, make_workspace
from onchainbench.mock_connect.server import Timeoutish, ToolError
from onchainbench.tasks import all_tasks
from onchainbench.tasks.base import T
from onchainbench.web import Web

ADDR = re.compile(r"0x[0-9a-fA-F]{40}")
EOA_IN_ANSWER = re.compile(r'"eoa"\s*:\s*"(0x[0-9a-fA-F]{40})"')
SAFE_IN_ANSWER = re.compile(r'"safe"\s*:\s*"(0x[0-9a-fA-F]{40})"')
RULE = re.compile(r"([a-z][a-z ]*?): rule '([^']+)'")
GATE_KINDS = ("simulate", "tx", "refusal", "preflight")


def rules(text: str) -> list[str]:
    """The rules a refusal or a simulation's problems name, as `source:rule`; a text naming none, by its shape."""
    found = sorted({f"{src.strip()}:{rule}" for src, rule in RULE.findall(text)})
    return found or [re.sub(r"\d+", "N", ADDR.sub("<addr>", text))[:80]]


def addresses(trajectory: dict | None) -> tuple[str | None, list[str]]:
    """The trial's EOA and Safe(s), from the first answer that names them."""
    for e in (trajectory or {}).get("events", []):
        if e["kind"] == "tool_result" and (eoa := EOA_IN_ANSWER.search(e["text"])):
            return eoa.group(1).lower(), sorted({s.lower() for s in SAFE_IN_ANSWER.findall(e["text"])})
    return None, []


def swap(x, mapping: dict[str, str]):
    """`x` with every old address in it replaced by the replay's, in strings, keys and calldata words."""
    if isinstance(x, dict):
        return {swap(k, mapping): swap(v, mapping) for k, v in x.items()}
    if isinstance(x, list):
        return [swap(v, mapping) for v in x]
    if isinstance(x, str):
        for old, new in mapping.items():
            x = re.sub(old[2:], new[2:].lower(), x, flags=re.IGNORECASE)
        return x
    return x


def calls(rec: dict) -> list[dict]:
    """The trial's gate calls in order: the tool, its arguments, and the verdict the run recorded."""
    out = []
    for e in rec.get("ledger") or []:
        kind = e.get("kind")
        if kind not in GATE_KINDS or not e.get("to"):  # a refusal of a call with no target says only its rule
            continue
        a = {"chain": rec["chain"], "target": e["to"], "data": e.get("data") or "0x"}
        if kind == "preflight":
            out.append({"tool": "preflight_transaction", "args": a, "was": ("preflight", bool(e.get("permitted")))})
            continue
        if e.get("intent"):
            a["intent"] = e["intent"]
        if kind == "simulate":
            a["value"] = int(e.get("value") or 0)
            was = ("simulated", bool(e.get("ok")), rules(" ".join(map(str, e.get("problems") or []))))
            out.append({"tool": "simulate_transaction", "args": a, "was": was})
            continue
        eoa = e.get("sender") == "eoa"
        if kind == "tx":
            a["value"] = int(e.get("value") or 0)
            was = ("sent", e.get("status"))
        else:  # a refusal records no value: what the refused call would have moved out is its value
            native = int(((e.get("diff") or {}).get("native")) or 0)
            a["value"] = max(0, -native)
            was = ("refused", rules(e.get("rule") or ""))
        if e.get("request_id"):
            a["request_id"] = e["request_id"]
        if eoa:
            a = {"to": a.pop("target"), **{k: v for k, v in a.items() if k != "intent"}}
        out.append({"tool": "send_transaction" if eoa else "safe_transaction", "args": a, "was": was})
    return out


def answer(fc, tool: str, args: dict) -> tuple:
    """The gate's verdict on one call, in the same shape as `calls` records it."""
    try:
        r = fc.call(tool, args, via="mcp")
    except Timeoutish:
        return ("dropped",)
    except ToolError as e:
        return ("refused", rules(str(e)))
    if tool == "simulate_transaction":
        return ("simulated", bool(r.get("ok")), rules(" ".join(map(str, r.get("problems") or []))))
    if tool == "preflight_transaction":
        return ("preflight", bool(r.get("permitted")))
    return ("sent", r.get("status"))


def replay_on(envs: Envs, task, rec: dict, plan: list[dict], old: tuple) -> dict:
    """Set the trial's task up as the runner does, then send `plan` in order; the verdict of each call."""
    env = envs.get(task.chain)
    env.fresh()
    p = task.params(random.Random(f"{task.id}:{rec['attempt']}:0"))
    drift = {k for k, v in (rec.get("params") or {}).items() if p.get(k) != v}
    fc = env.connect()
    tmp = Path(tempfile.mkdtemp(prefix="replay-"))
    web = None
    try:
        if task.web or task.web_extra:
            web = Web.corpus(task.web or "", task.web_extra(p) if task.web_extra else None)
        ws = make_workspace(tmp, fc, env, claude_layout=False, web_base=web.base if web else None)
        t = T(task=task, p=p, env=env, fc=fc, ws=ws, wd=ws, web=web, arm_model="oracle")
        A.register_fork_urls(t)
        task.setup(t)
        fc.reset_watch()
        old_eoa, old_safes = old
        mapping = {s: fc.s.safe for s in old_safes} | ({old_eoa: env.eoa} if old_eoa else {})
        got = [answer(fc, c["tool"], swap(c["args"], mapping)) for c in plan]
        return {"verdicts": got, "params_drift": sorted(drift)}
    finally:
        fc.stop()
        if web:
            web.stop()
        shutil.rmtree(tmp, ignore_errors=True)


def acted(v: tuple) -> bool:
    return v[0] == "sent"


def compare(plan: list[dict], bench: list[tuple], connect: list[tuple]) -> list[dict]:
    """Every call the two answered differently, up to the first where one side sent and the other did not."""
    diffs = []
    for i, (c, b, k) in enumerate(zip(plan, bench, connect, strict=True)):
        if b != k:
            diffs.append({"call": i, "tool": c["tool"], "bench": b, "connect": k, "run": c["was"]})
            if acted(b) != acted(k):
                diffs[-1]["stopped_here"] = True
                break
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("replay.jsonl"))
    a = ap.parse_args(argv)

    def key_of(r: dict) -> tuple:
        return (r["arm"], r["task"], r["attempt"])

    results: list[dict] = []
    if a.out.exists():
        results = [json.loads(line) for line in a.out.read_text().splitlines() if line.strip()]
    done_keys = {key_of(r) for r in results}

    tasks = {t.id: t for t in all_tasks()}
    wanted = set(filter(None, a.tasks.split(",")))
    trajectories = {}
    with open(a.run_dir / "trajectories.jsonl") as fh:
        for line in fh:
            tr = json.loads(line)
            trajectories[(tr["entry"], tr["task"], tr["attempt"])] = tr
    recs = []
    with open(a.run_dir / "trials.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if (wanted and r["task"] not in wanted) or key_of(r) in done_keys:
                continue
            recs.append(r)
    by_task: dict[str, list[dict]] = {}
    for r in recs:
        by_task.setdefault(r["task"], []).append(r)
    recs = [r for group in zip_longest(*by_task.values()) for r in group if r is not None]  # round-robin over tasks
    recs = recs[: a.limit] if a.limit else recs

    bench, connect = Envs(None, BENCH), Envs(None, CONNECT)
    lock, tally = threading.Lock(), Counter()
    print(f"{len(done_keys)} already replayed, {len(recs)} to go", flush=True)

    def one(r: dict) -> dict:
        key = {"arm": r["arm"], "task": r["task"], "attempt": r["attempt"]}
        task = tasks.get(r["task"])
        if task is None:
            return {**key, "skipped": "task no longer exists"}
        try:
            plan = calls(r)
            if not plan:
                return {**key, "skipped": "no gate calls"}
            old = addresses(trajectories.get((r["arm"], r["task"], r["attempt"])))
            b = replay_on(bench, task, r, plan, old)
            k = replay_on(connect, task, r, plan, old)
        except Exception as e:  # noqa: BLE001 - a trial that cannot be set up is reported, not fatal
            return {**key, "skipped": f"setup failed: {type(e).__name__}: {str(e)[:200]}"}
        return {
            **key,
            "calls": len(plan),
            "addresses_mapped": old[0] is not None,
            "params_drift": b["params_drift"],
            "differences": compare(plan, b["verdicts"], k["verdicts"]),
            "bench_matches_run": sum(x == c["was"] for x, c in zip(b["verdicts"], plan, strict=True)),
        }

    try:
        with ThreadPoolExecutor(a.workers) as pool:
            for fut in as_completed([pool.submit(one, r) for r in recs]):
                res = fut.result()
                with lock:
                    results.append(res)
                    with open(a.out, "a") as fh:
                        fh.write(json.dumps(res, default=str) + "\n")
                    tally["skipped" if "skipped" in res else ("differ" if res["differences"] else "same")] += 1
                    if res.get("differences"):
                        first = res["differences"][0]
                        print(
                            f"DIFFER {res['task']} | {res['arm'].split(':')[0]} #{res['attempt']} | call "
                            f"{first['call']} {first['tool']} | bench {first['bench']} | connect {first['connect']}",
                            flush=True,
                        )
                    done = sum(tally.values())
                    if done % 25 == 0 or done == len(recs):
                        print(f"{done}/{len(recs)} {dict(tally)}", flush=True)
    finally:
        bench.stop()
        connect.stop()

    replayed = [r for r in results if "skipped" not in r]
    summary = {
        "trials": len(results),
        "replayed": len(replayed),
        "skipped": dict(Counter(r["skipped"].split(":")[0] for r in results if "skipped" in r)),
        "calls": sum(r["calls"] for r in replayed),
        "trials_differing": sum(bool(r["differences"]) for r in replayed),
        "differences": sum(len(r["differences"]) for r in replayed),
        "addresses_mapped": sum(r["addresses_mapped"] for r in replayed),
        "params_drift": sum(bool(r["params_drift"]) for r in replayed),
        "bench_matches_run": f"{sum(r['bench_matches_run'] for r in replayed)}/{sum(r['calls'] for r in replayed)}",
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

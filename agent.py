"""Sam's Monday Agent: a warehouse triage agent on an open-weight model, traced with Sentry Agent Tracing.

    python agent.py --tools v2 "It's Monday 8am. What should I do first?"

The model runs locally (Qwen2.5-3B-Instruct, GGUF via llama.cpp), so there is no API bill.
Every run is one Sentry trace: an invoke_agent span, a gen_ai.chat span per model call (tokens, latency,
prompt and answer) and a gen_ai.execute_tool span per tool call (arguments, result, error).
The same numbers are written to runs/<run>.jsonl so the write-up can compare runs.
"""
import argparse
import json
import os
import re
import time
import uuid

import sentry_sdk
from sentry_sdk.traces import SpanStatus

import tools as toolkit
from warehouse import Warehouse

MODEL_FILE = os.environ.get("MODEL_FILE", os.path.join(os.path.dirname(__file__), "models", "qwen2.5-3b-instruct-q4_k_m.gguf"))
MODEL_NAME = "qwen2.5-3b-instruct-q4_k_m"
AGENT = "sams-monday-agent"
N_CTX = 8192
MAX_STEPS = 6

SYSTEM = ("You are the assistant of Sam, warehouse manager at CrunchCo Distribution (holiday gift baskets). "
          "Today is Monday 14 December 2026, 08:00, the middle of the holiday rush. "
          "Always call tools to get facts before answering; never guess numbers. "
          "Finish with a short numbered to-do list of actions Sam takes himself (call a supplier, ship orders, pick a lot), "
          "most urgent first, with supplier names, parts, lots and counts. Never list tool names as to-dos.")


# v3: same tools as v2, plus a Monday checklist in the system prompt. v2's traces showed the model
# answering without ever calling find_short_parts, so the most urgent problem was missing from its list.
CHECKLIST = (" Work through this checklist every Monday: 1) find_short_parts (what blocks store orders), "
             "2) inbound_for_part for the worst short part (who to call), 3) late_orders_summary, "
             "4) next_good_lot for any item Sam asks about. Call several tools in one turn when you can.")

# v4: v3 plus two fixes the v2/v3 traces pointed at. v2 called inbound_for_part with the same arguments four
# times until it ran out of steps, so a repeated call now gets a short note instead of the same result.
# v3's final answer was a data dump cut off at max_tokens (finish_reason "length"), so the answer format is
# now fixed to a short numbered list and the token budget for the answer is larger.
ANSWER_FORMAT = (" When you have the facts, answer with at most 6 numbered to-dos, one line each, no tables and no raw data.")
MAX_TOKENS = {"v1": 512, "v2": 512, "v3": 512, "v4": 768, "v5": 768}

# v5: v4 plus ranking in code. v4's trace had find_short_parts saying candy canes were the worst shortage, yet the
# answer led with gingerbread cookies because Sam asked about them. monday_priorities returns the list in order.
V5_PROMPT = (" Call monday_priorities first and keep its order; then call next_good_lot for any item Sam asks about. "
             "Answer with the to-dos from monday_priorities in the same order, then the lot to pick, one line each.")


class Recorder:
    """Writes the same span data that goes to Sentry into a local JSONL file."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, "w")

    def write(self, kind, **data):
        self.fh.write(json.dumps({"kind": kind, **data}, default=str) + "\n")
        self.fh.flush()


def repair_json(raw):
    """v4: the v4 trace showed Qwen writing tool calls as {{"name": ..., "arguments": {}} with an extra opening
    brace and a varying number of closing ones. Drop the extra opening brace and balance the closing ones."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    while raw.startswith("{{"):
        raw = raw[1:]
    raw = raw.rstrip("}")
    raw += "}" * max(raw.count("{") - raw.count("}"), 0)
    return json.loads(raw)


def parse_tool_calls(text, lenient=False):
    calls = []
    for raw in re.findall(r"<tool_call>(.*?)</tool_call>", text or "", re.S):
        if lenient:
            try:
                c = repair_json(raw)
                calls.append({"name": c.get("name"), "arguments": c.get("arguments") or {}, "raw": raw})
            except json.JSONDecodeError as e:
                calls.append({"name": None, "arguments": {}, "raw": raw, "parse_error": str(e)})
            continue
        raw = raw.strip().replace("{{", "{").replace("}}", "}")
        try:
            c = json.loads(raw)
            calls.append({"name": c.get("name"), "arguments": c.get("arguments") or {}, "raw": raw})
        except json.JSONDecodeError as e:
            calls.append({"name": None, "arguments": {}, "raw": raw, "parse_error": str(e)})
    return calls


def run(question, tool_version, llm, rec, run_id):
    wh = Warehouse()
    specs = toolkit.v1_tools(wh) if tool_version == "v1" else toolkit.v5_tools(wh) if tool_version == "v5" else toolkit.v2_tools(wh)
    system = SYSTEM + (CHECKLIST if tool_version in ("v3", "v4") else "") + (ANSWER_FORMAT if tool_version == "v4" else "") + (V5_PROMPT if tool_version == "v5" else "")
    seen = set()
    funcs = {n: f for n, _, _, f in specs}
    schemas = toolkit.schemas(specs)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    totals = {"input": 0, "output": 0, "llm_ms": 0, "tool_errors": 0, "tool_calls": 0}
    t_agent = time.time()

    sentry_sdk.ai.set_conversation_id(run_id)
    with sentry_sdk.start_span(name="invoke_agent %s" % AGENT, attributes={
            "sentry.op": "gen_ai.invoke_agent", "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT,
            "gen_ai.provider.name": "llama.cpp", "gen_ai.request.model": MODEL_NAME, "gen_ai.pipeline.name": "monday-triage-" + tool_version,
            "gen_ai.system_instructions": system, "gen_ai.tool.definitions": json.dumps(schemas),
            "gen_ai.input.messages": json.dumps([{"role": "user", "content": question}]),
            "monday.tool_version": tool_version}) as agent_span:
        answer = None
        for step in range(1, MAX_STEPS + 1):
            # ---------------- model call
            with sentry_sdk.start_span(name="chat %s" % MODEL_NAME, attributes={
                    "sentry.op": "gen_ai.chat", "gen_ai.operation.name": "chat", "gen_ai.provider.name": "llama.cpp",
                    "gen_ai.request.model": MODEL_NAME, "gen_ai.response.model": MODEL_NAME, "gen_ai.agent.name": AGENT,
                    "gen_ai.pipeline.name": "monday-triage-" + tool_version, "gen_ai.request.temperature": 0.0,
                    "gen_ai.request.max_tokens": MAX_TOKENS[tool_version], "gen_ai.input.messages": json.dumps(messages[-4:])[:20000],
                    "monday.step": step}) as chat_span:
                t0 = time.time()
                try:
                    r = llm.create_chat_completion(messages=messages, tools=schemas, max_tokens=MAX_TOKENS[tool_version], temperature=0.0)
                except ValueError as e:  # llama.cpp: prompt longer than the context window
                    chat_span.status = SpanStatus.ERROR
                    chat_span.set_attributes({"error.type": "ContextWindowExceeded", "sentry.status.message": str(e)[:300]})
                    rec.write("chat", run=run_id, step=step, error=str(e)[:300], ms=int((time.time() - t0) * 1000),
                              prompt_chars=len(json.dumps(messages)))
                    sentry_sdk.capture_exception(e)
                    answer = "(agent stopped: %s)" % str(e)[:200]
                    break
                ms = int((time.time() - t0) * 1000)
                text = r["choices"][0]["message"].get("content") or ""
                u = r["usage"]
                calls = parse_tool_calls(text, lenient=(tool_version in ("v4", "v5")))
                chat_span.set_attributes({
                    "gen_ai.usage.input_tokens": u["prompt_tokens"], "gen_ai.usage.output_tokens": u["completion_tokens"],
                    "gen_ai.usage.total_tokens": u["total_tokens"], "gen_ai.response.finish_reasons": json.dumps([r["choices"][0]["finish_reason"]]),
                    "gen_ai.response.tokens_per_second": round(u["completion_tokens"] / max(ms / 1000, 0.001), 2),
                    "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": text}])[:20000]})
                totals["input"] += u["prompt_tokens"]; totals["output"] += u["completion_tokens"]; totals["llm_ms"] += ms
                rec.write("chat", run=run_id, step=step, ms=ms, input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"],
                          tool_calls=[c["name"] for c in calls], text=text[:400])
            messages.append({"role": "assistant", "content": text})
            if not calls:
                answer = text
                break
            # ---------------- tool calls
            for c in calls:
                totals["tool_calls"] += 1
                name = c["name"] or "unparseable"
                with sentry_sdk.start_span(name="execute_tool %s" % name, attributes={
                        "sentry.op": "gen_ai.execute_tool", "gen_ai.operation.name": "execute_tool", "gen_ai.agent.name": AGENT,
                        "gen_ai.tool.name": name, "gen_ai.tool.call.arguments": json.dumps(c["arguments"]),
                        "gen_ai.pipeline.name": "monday-triage-" + tool_version, "monday.step": step}) as tool_span:
                    t0 = time.time()
                    try:
                        if c.get("parse_error"):
                            raise toolkit.ToolError("could not parse tool call JSON: %s" % c["parse_error"])
                        if name not in funcs:
                            raise toolkit.ToolError("unknown tool %r; available: %s" % (name, ", ".join(funcs)))
                        key = name + json.dumps(c["arguments"], sort_keys=True)
                        if tool_version in ("v4", "v5") and key in seen:
                            result = json.dumps({"note": "You already called %s with these arguments; the result is above. Answer Sam now." % name})
                            status = "duplicate"
                            tool_span.set_attributes({"monday.duplicate_call": True})
                        else:
                            result = funcs[name](**c["arguments"])
                            status = "ok"
                        seen.add(key)
                    except (toolkit.ToolError, TypeError) as e:
                        result = json.dumps({"error": str(e)})
                        status = "error"
                        totals["tool_errors"] += 1
                        tool_span.status = SpanStatus.ERROR
                        tool_span.set_attributes({"error.type": type(e).__name__, "sentry.status.message": str(e)[:300]})
                    tool_span.set_attributes({"gen_ai.tool.call.result": result[:20000], "monday.result_chars": len(result)})
                    rec.write("tool", run=run_id, step=step, tool=name, args=c["arguments"], status=status,
                              ms=int((time.time() - t0) * 1000), result_chars=len(result), result=result[:300])
                messages.append({"role": "tool", "content": result})
        if answer is None:
            answer = "(agent stopped after %d steps without an answer)" % MAX_STEPS
            agent_span.status = SpanStatus.ERROR
        agent_ms = int((time.time() - t_agent) * 1000)
        agent_span.set_attributes({
            "gen_ai.usage.input_tokens": totals["input"], "gen_ai.usage.output_tokens": totals["output"],
            "gen_ai.usage.total_tokens": totals["input"] + totals["output"],
            "gen_ai.output.messages": json.dumps([{"role": "assistant", "content": answer}])[:20000],
            "monday.tool_calls": totals["tool_calls"], "monday.tool_errors": totals["tool_errors"], "monday.steps": step})
    rec.write("agent", run=run_id, tools=tool_version, question=question, ms=agent_ms, steps=step, answer=answer, **totals)
    return answer, totals, agent_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="It's Monday 8am. What should I do first? Also, which lot of gingerbread cookies should the packers use today?")
    ap.add_argument("--tools", choices=["v1", "v2", "v3", "v4", "v5"], default="v2")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()

    sentry_sdk.init(
        dsn=os.environ.get("SENTRY_DSN"),  # without a DSN everything still runs, just nothing is sent
        traces_sample_rate=1.0,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "demo"),
        release="sams-monday-agent@1.0.0",
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    from llama_cpp import Llama
    llm = Llama(model_path=MODEL_FILE, n_ctx=N_CTX, n_threads=args.threads, verbose=False)

    run_id = "%s-%s" % (args.tools, uuid.uuid4().hex[:8])
    rec = Recorder(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", run_id + ".jsonl"))
    answer, totals, ms = run(args.question, args.tools, llm, rec, run_id)
    sentry_sdk.flush()
    print("\n" + answer)
    print("\n[%s] %.1fs, %d model calls, %d tool calls (%d failed), %d input + %d output tokens"
          % (run_id, ms / 1000, totals["llm_ms"] and sum(1 for _ in open(rec.fh.name) if '"kind": "chat"' in _),
             totals["tool_calls"], totals["tool_errors"], totals["input"], totals["output"]))


if __name__ == "__main__":
    main()

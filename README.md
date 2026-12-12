# Sam's Monday Agent

A small warehouse triage agent that runs on an open-weight model on a laptop CPU. Sentry Agent Tracing shows what it does on each run. It answers one question for Sam, the manager of a holiday gift-basket warehouse: *"It's Monday 8am. What should I do first? Also, which lot of gingerbread cookies should the packers use today?"*

Every run is one Sentry trace:

- one `gen_ai.invoke_agent` span
- one `gen_ai.chat` span per model call, with tokens, latency, finish reason, prompt and answer
- one `gen_ai.execute_tool` span per tool call, with arguments, result and error

The same numbers go to `runs/<run>.jsonl`, so runs can be compared offline.

Entry for the DEV Sentry Agent Tracing Challenge (#sentrychallenge).

## Why open-weight

The model is Qwen2.5-3B-Instruct (GGUF, q4_k_m) through llama.cpp. There is no API key and no bill, and the whole thing runs on two CPU cores. A 3B model makes plenty of mistakes, and that is the point: each version below fixes one problem that a Sentry trace made visible.

## Five versions, five traces

| Version | Change | Sentry showed | Model calls | Tool calls (failed) | Tokens in + out | Time | Answer |
|---|---|---|---|---|---|---|---|
| v1 | naive tools: `list_open_orders` returns everything, `get_lot` needs an exact id | the tool span returns 275,929 characters, and the next `gen_ai.chat` span fails: 128,361 tokens requested against an 8,192 window. Sentry opened issue MONDAY-AGENT-1 | 2 | 1 (0) | 440 + 66 | 24 s | none (crash) |
| v2 | task-shaped tools (`find_short_parts`, `inbound_for_part`, `late_orders_summary`, `next_good_lot`, `supplier_scorecard`), name lookup, results capped at 2,500 chars | 13 spans: `inbound_for_part` called 4 times with the same arguments, never `find_short_parts`; the agent ran out of steps | 6 | 6 (0) | 10,134 + 967 | 231 s | none (step limit) |
| v3 | v2 + a Monday checklist in the system prompt | `find_short_parts` is called first, candy canes found short by 223, but the last `gen_ai.chat` span ends with finish reason `length`: a data dump cut off | 2 | 4 (0) | 2,654 + 757 | 177 s | partial |
| v4 | v3 + repeated-call guard, short answer format, bigger answer budget, lenient tool-call JSON | first try: 15 of 16 `execute_tool` spans errored with `could not parse tool call JSON`, because the model writes `{{"name": ...}` with an extra brace. After the parser fix: see below | 2 | 2 (0) | 2,019 + 178 | 76 s | 6 short to-dos with the right lot (LOT-7C6C1FEC), but candy canes are missing |
| v5 | v4 + ranking in code: a `monday_priorities` tool returns the to-do list already in order, the model words it and adds the lot | candy canes first, then gingerbread cookies, then late orders, then the lot. The repeated-call guard fired twice (spans with `monday.duplicate_call`) | 3 | 5 (0) | 3,635 + 398 | 112 s | correct and complete |

v4 is the first run that ends with a usable answer: 3x faster than v3, a fifth of v2's tokens, and the right lot for the packers. It still isn't right. The trace shows `find_short_parts` returned candy canes as the worst shortage (short 223), but the model's answer leads with gingerbread cookies, because that is what Sam asked about.

v5 moves the ranking into code. The model now calls `monday_priorities`, keeps its order and adds the lot:

```
Call Harvest Hollow Nut Co. about Candy Canes (12 ct): short 223 units, blocks Gingerbread House Kit Basket, ...
Call Prairie Crunch Snacks about Gingerbread Cookies (10 ct): short 31 units, blocks Classic Holiday Cookie Basket, ...
Ship the late store orders that good stock covers: 141 orders are late, ...
Pick the lot LOT-7C6C1FEC of gingerbread cookies today.
```

It costs one more model call than v4 (112 s against 76 s), and it is the first version whose answer is right.

The numbers are from the runs in `runs/`. Run it yourself and your timings will differ.

## What the traces looked like

![AI Agents dashboard in Sentry: 18 model calls, 26,990 tokens, and the top tool is "unparseable"](docs/agents-overview.png)

v1 ends in an error: the tool result blew the context window.

![v1 trace](docs/trace-v1.png)

![v2 trace](docs/trace-v2.png)

![v4 first try: every tool call unparseable](docs/trace-v4-parse-errors.png)

![v4 trace](docs/trace-v4.png)

![v5 trace](docs/trace-v5.png)

v2, from `sentry trace view` (the agent asks for the same inbound shipments four times and never finds the shortage):

```
gen_ai.invoke_agent — invoke_agent sams-monday-agent  (3m 51.2s)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (36.5s)
├─ gen_ai.execute_tool — execute_tool late_orders_summary  (4ms)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (23.1s)
├─ gen_ai.execute_tool — execute_tool next_good_lot  (1ms)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (32.1s)
├─ gen_ai.execute_tool — execute_tool inbound_for_part  (1ms)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (1m 2.9s)
├─ gen_ai.execute_tool — execute_tool inbound_for_part  (1ms)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (37.8s)
├─ gen_ai.execute_tool — execute_tool inbound_for_part  (1ms)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (38.5s)
└─ gen_ai.execute_tool — execute_tool inbound_for_part  (1ms)
```

v4 after the fixes:

```
gen_ai.invoke_agent — invoke_agent sams-monday-agent  (1m 15.6s)
├─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (34.4s)
├─ gen_ai.execute_tool — execute_tool find_short_parts  (6ms)
├─ gen_ai.execute_tool — execute_tool next_good_lot  (0ms)
└─ gen_ai.chat — chat qwen2.5-3b-instruct-q4_k_m  (41.2s)
```

## Run it

```bash
pip install -r requirements.txt
mkdir -p models && curl -L -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
export SENTRY_DSN=...        # optional
python agent.py --tools v5
```

Instrumentation is in `agent.py`: plain `sentry_sdk.start_span` with the `gen_ai.*` attributes from Sentry's AI agent conventions. No framework is involved, so it works with any local model.

## Files

```
agent.py       the agent loop and the Sentry spans (v1 to v5)
tools.py       v1 naive tools, v2 task-shaped tools, v5 ranked priorities
warehouse.py   queries over the CSV snapshot
data/          the warehouse snapshot (downloaded on the first run)
runs/          one JSONL file per run (written locally)
```

## Data

`data/` is filled on the first run with the Holiday Rush Supply Chain dataset from the InterSystems developer contest setup repository ([isc-chlangle/sc-developer-contest-setup](https://github.com/isc-chlangle/sc-developer-contest-setup), MIT license), pinned to one commit. It is a fictional company (CrunchCo Distribution).

## License

MIT, Mohit Babel.

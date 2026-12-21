# Bank Data Ops Agent: Project Specification

> **How to use this file:** put it in an empty folder as `PROJECT_SPEC.md`, open Claude Code in that folder, and paste the kickoff prompt from Section 12. Build **one phase at a time**. After each phase, stop and do that phase's "Understand it" checklist yourself before moving on. The interview will test whether *you* understand the flow, not whether the code exists.

---

## 1. What we are building

An AI agent that answers plain-English questions about banking transaction data by **writing SQL, running it, reconciling source vs target data, and explaining the result**.

Example questions it must handle:

- "How many transactions were loaded into the target table in November 2026?"
- "Which accounts have mismatched totals between source and target last month?"
- "Are there duplicate transaction IDs in the target table?"
- "Show the 5 customers with the highest total card spend."
- "If we raised the card transaction fee from 1.5% to 2%, how much extra revenue would November have produced?"

Why this project: it shows LLMs, AWS Bedrock, LangGraph agents, tool calling, APIs, evaluation, guardrails and deployment, built on top of 9 years of banking data and reconciliation experience.

---

## 2. Tech stack (fixed, do not swap)

| Area | Choice |
|---|---|
| Language | Python 3.11+ |
| LLM | **AWS Bedrock**, a Claude model, via `langchain-aws` (`ChatBedrockConverse`) |
| Agent framework | **LangGraph**, built as an explicit `StateGraph` (not the prebuilt `create_react_agent`), so every node and edge is visible |
| Database | **DuckDB** (single local file, no server) |
| API | **FastAPI** + Uvicorn, request/response models in **Pydantic** |
| Tracing / evaluation | **LangSmith** (optional, switched on by environment variable) |
| Tests | **pytest** |
| Packaging | `requirements.txt`, `Dockerfile`, `Makefile` |
| Front end (stretch) | One static HTML page served by FastAPI |

Configuration comes from environment variables only (`.env`, with a committed `.env.example`):

```
AWS_REGION=us-east-1
AWS_PROFILE=default
BEDROCK_MODEL_ID=<model ID or inference profile ID copied from the Bedrock console>
MAX_TOKENS=1024
AGENT_RECURSION_LIMIT=12
SQL_ROW_LIMIT=200
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=bank-data-ops-agent
```

**Never commit `.env`, AWS keys or `.venv/`.** Add them to `.gitignore` in Phase 0.

---

## 3. Folder structure

```
bank-data-ops-agent/
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── Makefile
├── Dockerfile
├── data/
│   └── bank.duckdb                # generated, git-ignored
├── scripts/
│   └── generate_data.py           # builds the sample dataset with known problems
├── app/
│   ├── __init__.py
│   ├── config.py                  # reads env vars (pydantic-settings)
│   ├── llm.py                     # creates the Bedrock chat model
│   ├── db.py                      # DuckDB connection (read-only for the agent)
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── schema_tools.py        # list_tables, describe_table
│   │   ├── sql_tool.py            # run_sql (guarded)
│   │   ├── reconcile_tool.py      # reconcile_source_target
│   │   ├── quality_tool.py        # data_quality_check
│   │   └── scenario_tool.py       # simulate_fee_change (Phase 6)
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py               # AgentState definition
│   │   ├── prompts.py             # system prompt
│   │   └── graph.py               # StateGraph: nodes, edges, compile
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                # FastAPI app
│   │   └── schemas.py             # request/response models
│   └── static/
│       └── index.html             # Phase 7 stretch
├── evals/
│   ├── questions.jsonl            # test questions + expected answers
│   └── run_evals.py               # scores the agent
└── tests/
    ├── test_sql_guard.py
    ├── test_reconcile.py
    ├── test_quality.py
    └── test_api.py
```

---

## 4. Sample data (`scripts/generate_data.py`)

Generate a **reproducible** dataset (fixed random seed) in `data/bank.duckdb`. Use realistic but fake data; no real names or card numbers.

| Table | Rows | Columns |
|---|---|---|
| `customers` | 200 | `customer_id`, `full_name`, `city`, `segment` (Retail / Premium / Business), `created_date` |
| `accounts` | 300 | `account_id`, `customer_id`, `account_type` (Savings / Current / Card), `opened_date`, `status` |
| `source_transactions` | ~20,000 | `txn_id`, `account_id`, `txn_date`, `amount`, `currency`, `channel` (Card / Transfer / ATM / Online), `merchant_category` |
| `target_transactions` | ~20,000 | same columns as source, plus `load_batch_id`, `loaded_at` |

Date range: 1 Sep 2026 to 30 Nov 2026.

**Deliberately inject these problems into `target_transactions`** so the agent has something real to find (this mirrors source-to-target loads in a bank warehouse):

1. ~40 source rows **missing** from target.
2. ~25 rows where target `amount` differs from source (rounding / truncation errors).
3. ~15 **duplicate** `txn_id`s in target (a batch loaded twice).
4. ~10 rows with `NULL` `currency` in target.
5. ~5 target rows whose `txn_id` does not exist in source (orphans).

The script must also write `data/injected_issues.json` listing exactly what was injected (counts and affected IDs). **The evals use this file as the answer key.**

---

## 5. Tools (the agent's hands)

Every tool is a LangChain `@tool` with a clear docstring (the docstring is what the model reads to decide when to use it), typed arguments, and a structured return value (dict or JSON string). Tools never raise uncaught exceptions to the graph: they return `{"error": "...", "hint": "..."}` so the model can correct itself.

| Tool | Purpose | Rules |
|---|---|---|
| `list_tables()` | Names of all tables | — |
| `describe_table(table_name)` | Columns, types, row count, 3 sample rows | Reject unknown table names |
| `run_sql(query)` | Run a query and return rows | **SELECT/WITH only.** Reject `INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, COPY, ATTACH, PRAGMA` and multiple statements. Open DuckDB **read-only**. Wrap the query to cap rows at `SQL_ROW_LIMIT`. Return `{columns, rows, row_count, truncated}` |
| `reconcile_source_target(start_date, end_date)` | Compare source vs target for a date range | Return: source count/total, target count/total, missing-in-target count + sample IDs, orphans count + sample IDs, amount-mismatch count + samples (source vs target amount), duplicate txn_ids in target |
| `data_quality_check(table_name)` | Profile one table | Return per-column null counts, duplicate key count, min/max dates, negative amounts |
| `simulate_fee_change(channel, current_fee_pct, new_fee_pct, month)` *(Phase 6)* | Pricing scenario | Compute revenue at current vs new fee from real transactions; return both totals and the difference. Pure Python/SQL, no LLM inside |

---

## 6. Agent design (`app/agent/`)

### State (`state.py`)
```
AgentState:
  messages: list of messages (use LangGraph's add_messages reducer)
  sql_queries: list[str]        # every SQL the agent ran, for transparency
  tool_calls_count: int
```

### Graph (`graph.py`)
```
START → guard → agent ──(has tool calls?)──► tools ──► agent
                  │                                    (loop)
                  └──(no tool calls)──► END
```

- **`guard` node:** basic input checks before any LLM call: empty question, question longer than 1,000 characters, and obvious injection phrases (e.g. "ignore previous instructions", "drop table"). If blocked, return a polite refusal and go to END.
- **`agent` node:** calls the Bedrock model with tools bound (`model.bind_tools(tools)`) and the system prompt.
- **`tools` node:** LangGraph `ToolNode`; also appends any SQL run to `state.sql_queries` and increments `tool_calls_count`.
- **Conditional edge:** if the last AI message has tool calls → `tools`, else → `END`.
- **Limits:** compile and invoke with `recursion_limit=AGENT_RECURSION_LIMIT` so a confused agent cannot loop forever; catch `GraphRecursionError` and return a clear "couldn't finish" message.
- **Memory:** compile with a `MemorySaver` checkpointer so a `thread_id` keeps the conversation (follow-up questions like "and for October?" must work).

### System prompt (`prompts.py`): must say
- You are a data operations assistant for a bank's data warehouse.
- Always inspect the schema (`list_tables` / `describe_table`) before writing SQL you're unsure about.
- Never guess numbers: every figure in the answer must come from a tool result.
- Prefer `reconcile_source_target` and `data_quality_check` over hand-written SQL when they fit.
- If a tool returns an error, read the hint, fix the query and try again (max 2 retries).
- Answer format: a 1–2 sentence direct answer, then key figures as a short list, then "How I got this" naming the tools/SQL used.
- If the question is outside the data available, say so plainly.

---

## 7. API (`app/api/`)

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "model": BEDROCK_MODEL_ID}` |
| `POST /ask` | `{"question": str, "thread_id": str \| null}` | `{"answer": str, "thread_id": str, "sql_queries": [str], "tool_calls": int, "latency_ms": int}` |
| `GET /` *(Phase 7)* | — | serves `static/index.html` |

- Generate a `thread_id` (UUID) if none is sent.
- Log every request: thread_id, question length, tool_calls, latency, errors (Python `logging`, JSON lines). **Do not log full question text at INFO level.**
- Return HTTP 400 for blocked/invalid input, 504 if the agent hits the recursion limit, 500 with a safe message for unexpected errors.

---

## 8. Evaluation (`evals/`)

`questions.jsonl`: 12–15 questions. Each line:
```json
{"id": "q01", "question": "How many transactions are missing from the target table for Nov 2026?", "expected": {"type": "number", "value": 14}, "tolerance": 0}
```
(Expected values are computed from `injected_issues.json` / the data itself by a helper, **not typed by hand**.)

Cover: simple counts, totals, missing rows, duplicates, mismatched amounts, null checks, a top-N query, a follow-up question using the same thread, an out-of-scope question (expected: says it can't answer), an injection attempt (expected: refused), and one fee scenario (Phase 6).

`run_evals.py`:
- Runs every question through the agent.
- Scores numeric answers by extracting numbers from the answer and comparing to expected (within tolerance); scores refusals by checking the response type.
- Prints a table: id, pass/fail, latency, tool calls; then overall accuracy, average latency, total tool calls.
- Saves results to `evals/results_<timestamp>.json`.
- **Target: ≥ 80% pass.** Record the score in the README.

If `LANGSMITH_TRACING=true`, every run is traced so you can open a failed question and see each step.

---

## 9. Tests (`tests/`, no AWS calls)

- `test_sql_guard.py`: SELECT allowed; DELETE/DROP/UPDATE/multiple statements/`ATTACH` rejected; row cap applied.
- `test_reconcile.py`: on the generated data, reconcile finds exactly the counts in `injected_issues.json`.
- `test_quality.py`: null and duplicate counts are correct.
- `test_api.py`: uses FastAPI `TestClient` with the LLM **mocked** (a fake model that returns a fixed tool call then a fixed answer); checks response shape, 400 on empty question, thread_id returned.

`make test` must pass with no AWS credentials.

---

## 10. Packaging and running

`Makefile` targets:
```
make setup     # create venv, install requirements
make data      # run scripts/generate_data.py
make test      # pytest
make run       # uvicorn app.api.main:app --reload
make evals     # python evals/run_evals.py
make docker    # build and run the container
```

`Dockerfile`: slim Python base, non-root user, installs requirements, copies `app/` and `scripts/`, generates data at build time, runs Uvicorn on port 8000. AWS credentials are passed at run time as environment variables, never baked into the image.

**Cost safety:** before Phase 2, set an AWS billing alarm (e.g. $10). Keep `MAX_TOKENS` at 1024. A full eval run should cost well under $1 on a small Claude model.

---

## 11. Build phases (one at a time)

Each phase ends with **"Understand it"**: questions you must be able to answer out loud *without looking at the code*. If you can't, ask Claude Code to explain, then re-read the files.

### Phase 0: Project skeleton
Folder structure, `requirements.txt`, `.gitignore`, `.env.example`, `config.py`, `Makefile`, git init.
**Understand it:** Why are settings in env vars? What's in `.gitignore` and why?

### Phase 1: Data
`generate_data.py`, `injected_issues.json`, `db.py` (read-only connection).
**Understand it:** What 5 problems were injected and why do they mirror real warehouse loads? Why read-only?

### Phase 2: Bedrock connection
`llm.py`; a tiny script `scripts/hello_bedrock.py` that sends one prompt and prints the reply plus token usage.
**Understand it:** What's a model ID vs inference profile? How does boto3 find credentials? What does `max_tokens` control?

### Phase 3: Tools + tests
All tools except the scenario tool; `tests/test_sql_guard.py`, `test_reconcile.py`, `test_quality.py`.
**Understand it:** How does the model decide which tool to call (hint: docstrings + schema)? Why return errors instead of raising? How does the SQL guard work?

### Phase 4: The LangGraph agent
`state.py`, `prompts.py`, `graph.py`; a CLI script `scripts/ask.py "question"` that prints the answer and every step.
**Understand it:** Draw the graph from memory. What does the conditional edge check? What does `add_messages` do? What happens at the recursion limit? How does `thread_id` give memory?

### Phase 5: API
FastAPI app, schemas, logging, error codes, `test_api.py` with mocked LLM.
**Understand it:** Walk through one request end to end: HTTP → guard → agent → tools → response. Why mock the LLM in tests?

### Phase 6: Evaluation + scenario tool
`simulate_fee_change`, `questions.jsonl`, `run_evals.py`, LangSmith tracing; run evals, fix failures, record score.
**Understand it:** How do you score an LLM answer automatically? Pick one failed question: what did the trace show and what did you change?

### Phase 7: Docker, front end, README
Dockerfile, `static/index.html` (text box, answer area, collapsible "SQL used" section, thread kept in the page), README.
**Understand it:** How would you deploy this on AWS (ECS Fargate or Lambda + API Gateway)? What would you monitor in production?

### README must contain
- One-paragraph summary and the business problem (source-to-target reconciliation in banking).
- Architecture diagram (Mermaid) of API → graph → tools → DuckDB / Bedrock.
- Setup and run steps; example questions and real answers.
- Eval score table.
- **"What broke and how I fixed it"**: 3–5 real issues from the build (these become interview stories).
- "What I'd do for production": Bedrock Guardrails, IAM least privilege, a real warehouse instead of DuckDB, caching, model routing (small model for simple questions), CI/CD, monitoring.

---

## 12. Kickoff prompt for Claude Code

Paste this to start, and repeat with the next phase number each time:

```
Read PROJECT_SPEC.md fully. Implement Phase 0 only.
Rules:
- Follow the spec's tech stack and folder structure exactly.
- After writing the code, explain each file you created in plain English,
  in the order a request flows through the system.
- Run any tests or scripts for this phase and show me the output.
- Then stop and wait. Do not start the next phase until I say so.
- If anything in the spec is unclear or wrong for current library versions,
  tell me before changing the design.
```

---

## 13. Done means

- [ ] `make test` passes without AWS credentials
- [ ] `make evals` scores ≥ 80% and the score is in the README
- [ ] `POST /ask` answers all 5 example questions in Section 1 correctly
- [ ] Injection attempt and write-SQL attempt are both refused
- [ ] A follow-up question in the same thread works
- [ ] Docker image builds and runs
- [ ] README has the diagram, eval table and "What broke" section
- [ ] Repo is public on GitHub with meaningful commits (one or more per phase, not one giant commit)
- [ ] You can draw the graph and explain one request end to end from memory

---

## 14. How this maps to the job description

| JD asks for | Where it's shown |
|---|---|
| LLMs / Generative AI | Bedrock Claude model driving the agent |
| AWS AI services, AWS proficiency | Bedrock, IAM credentials, deployment plan for ECS/Lambda |
| AI agents & workflow integration, agentic AI | LangGraph StateGraph with tools, memory and loop limits |
| LangGraph / LangSmith | Explicit graph; LangSmith tracing and evals |
| Building, debugging, optimizing agents | Evals, traces, "What broke" section, recursion limits, token caps |
| Scenario modelling (pricing) | `simulate_fee_change` tool |
| APIs interacting with AI models | FastAPI `/ask` |
| Front end + back end | Static HTML page + FastAPI |
| DevOps | Makefile, tests, Dockerfile, deployment plan |
| Performance, scalability, reliability | Row caps, token caps, read-only DB, error handling, model routing plan |

**Next project (reuse this flow):** a RAG assistant over bank policy documents using Bedrock embeddings + a vector store, then combine both into one agent with a router node (data questions → this agent, policy questions → RAG). Graph DB (Neptune) can come later as a knowledge-graph tool.

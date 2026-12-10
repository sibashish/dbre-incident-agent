# RelevanceCheck gate: hand-built vs LangChain structured output

First comparison, 2026-12-09. Part of the "hand-built vs LangChain" comparison for this repo (lines of code, latency, traceability, test effort).

## In plain words

- **What the gate is**: after the assistant searches the database and finds a few candidate tickets and playbooks, the gate is the step where an LLM acts as a strict reviewer: is this really a database / tech problem (or off topic, like "best pizza in New York")? Which candidate Jira tickets genuinely match, dropping look-alikes? Which one playbook fits, if any? Its answer must come back in a fixed form, the Pydantic `RelevanceCheck` (`is_valid_db_issue`, `relevant_jira_ids`, `relevant_standard_id`). The search finds candidates; the gate decides what is shown.
- **What was compared**: not "Pydantic vs LangChain". Both versions use the same Pydantic form, the same instructions, the same model (Claude Haiku) and the same search results. The only difference is who carries the question to the LLM and brings the filled-in form back: our own helper code (hand-built) or the LangChain library. Same exam paper and answer sheet, two different couriers.
- **What a test case is**: one of 61 questions in `evals/triage_golden.json`, each with the correct outcome written in advance. For example `bench-q2`, "ERROR 1205 (HY000): Lock wait timeout exceeded; try restarting transaction": a valid DB issue, show DBRE-104, never show the look-alike DBRE-192, playbook STD-PERF-02; or `off-pizza`, "What is the best pizza recipe in New York?": not a DB issue, show nothing. For every case the eval runs the whole pipeline (search pgvector → rerank → gate) and compares the gate's form with the expected outcome; the scores add these up across all 61 cases.
- **What was found**: both versions passed every threshold and behaved almost the same; the LangChain one missed one ticket in one borderline case that also changed in the hand-built run without any code change, so the difference is normal run-to-run variation. The real differences are practical: 4 lines of code and automatic LangSmith tracing with LangChain; a fallback and full control in the hand-built version.

## What was compared

The same gate, same prompt, same Pydantic schema (`RelevanceCheck`), same retrieval, reranker and engine filter, same 61 golden cases (`evals/triage_golden.json`, 16 held out), same model family:

| | Hand-built (default) | LangChain (`GATE_IMPL=langchain`) |
|---|---|---|
| Call | `call_llm(..., response_schema=RelevanceCheck)` → `helper/claude_helper.py` (Anthropic SDK structured parsing) | `init_chat_model("anthropic:claude-haiku-5-5").with_structured_output(RelevanceCheck).invoke(...)` |
| Model | Claude Haiku 5.5, falls back to Sonnet 5.5 on errors or refusals | Claude Haiku 5.5 only, no fallback |
| Code | own helper with fallback and refusal handling | 4 lines (`check_relevance_langchain` in `vectordb_rag_troubleshooting.py`) |
| Tracing | none unless wrapped (`@traceable` / `wrap_anthropic`) | automatic: 61 runs in LangSmith (`dbre-incident-agent-development`), ~3,100 tokens and ~0.9 s per gate call |

Run with `RUN_EVALS=1 LLM_PROVIDER=claude pytest -s`, then the same with `GATE_IMPL=langchain`. Query embeddings came from the embedding cache (identical inputs for both runs). Raw results: `evals/results/comparisons/2026-12-09-gate-hand-built-claude.json` and `…-langchain-claude.json` (the file name tells them apart; from now on the eval also writes a `gate_impl` field and LangChain runs get their own results file).

## Results (one run each)

| Metric | Hand-built | LangChain | Threshold |
|---|---:|---:|---|
| scope accuracy | 100% | 100% | ≥ 95% |
| Jira recall | 100% | 97.1% | ≥ 80% |
| forbidden Jira rate | 0% | 0% | ≤ 10% |
| no-runbook clean rate | 100% | 100% | ≥ 66% |
| standard precision | 95.3% | 95.0% | ≥ 80% |
| standard recall | 96.4% | 92.9% | ≥ 70% |
| standard attach rate | 79.6% | 74.1% | info |
| case flips vs the 2026-12-06 baseline | 4 | 6 | – |
| eval wall time | 157 s | 109 s | – |

## What it shows

- **Equivalent within run-to-run variance.** Both pass every threshold. The LangChain gate missed one Jira (`bench-q2`: showed DBRE-258 instead of DBRE-104) and a few playbook choices, but `bench-q2` and `hold2-hnsw` also flipped in the hand-built run with no code change: these cases are borderline. One run each cannot separate a 1–2 case difference; run each 3 times and compare means and spread before claiming either is better.
- **Wall time is not a fair speed comparison**: the first run also loaded the reranker model from disk.
- **The real differences are engineering ones**: far less code and free tracing with LangChain; explicit fallback (Haiku → Sonnet) and refusal handling in the hand-built helper. The two also force the schema through different mechanisms (Anthropic structured parsing vs LangChain's default tool calling), which can matter on borderline cases.

## Next

1. Three runs of each, mean and spread per metric.
2. Add a fallback to the LangChain version (`model.with_fallbacks([...])`) to compare like with like.
3. Wrap the hand-built Anthropic client (`wrap_anthropic`) so both appear in LangSmith, then compare tokens and latency per call from the traces.

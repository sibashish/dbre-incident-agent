# RelevanceCheck gate: hand-built vs LangChain structured output

First comparison, 2026-12-09. Part of the "hand-built vs LangChain" comparison for this repo (lines of code, latency, traceability, test effort).

## What was compared

The same gate, same prompt, same Pydantic schema (`RelevanceCheck`), same retrieval, reranker and engine filter, same 61 golden cases (`evals/triage_golden.json`, 16 held out), same model family:

| | Hand-built (default) | LangChain (`GATE_IMPL=langchain`) |
|---|---|---|
| Call | `ask_llm(..., response_schema=RelevanceCheck)` → `helper/claude_helper.py` (Anthropic SDK structured parsing) | `init_chat_model("anthropic:claude-haiku-5-5").with_structured_output(RelevanceCheck).invoke(...)` |
| Model | Claude Haiku 5.5, falls back to Sonnet 5.5 on errors or refusals | Claude Haiku 5.5 only, no fallback |
| Code | own helper with fallback and refusal handling | 4 lines (`check_relevance_gate_lc` in `vectordb_rag_troubleshooting.py`) |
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

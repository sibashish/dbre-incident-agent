# LLM Evals: how this repo does it

How the gate eval in `evals/` works, what it found, and how to run it. It covers this repo only; general eval concepts are not repeated here.

---

## 1. How this repo does it

| Piece | Location |
| :--- | :--- |
| System under test | `run_retrieval_and_gate()` in `vectordb_rag_troubleshooting.py` |
| Golden set (61 cases in 5 groups: 47 earlier cases, including 16 held-out `hold2-*` cases never used for tuning, plus 14 `seed-*` cases for the E-020 seed data; the earlier `hold-*` cases are retired as held-out) | `evals/triage_golden.json` |
| Runner, scorers, thresholds | `evals/test_triage_gate.py` |
| Baseline comparison (printed after each run) | `evals/compare_baseline.py` |
| Results | `evals/results/latest-<target>.json` (Gemini), `latest-<target>-claude.json` (Claude); reranker on by default; `-norerank` suffix with `RERANKER=off` |
| LLM under test | `LLM_PROVIDER=gemini` (default) or `claude`, via `helper/llm.py` |

```bash
RUN_EVALS=1 pytest -s                            # docker backend, Gemini gate
RUN_EVALS=1 EVAL_DB_TARGET=pinecone pytest -s    # another backend
RUN_EVALS=1 LLM_PROVIDER=claude pytest -s        # Claude gate
```

For the full step-by-step procedure, see [section 3](#3-running-the-eval-manually-step-by-step).

**Metrics and thresholds** (all in `compute_metrics()`; the test fails if any threshold is missed):

| Metric | Threshold | Measures |
| :--- | :--- | :--- |
| `scope_accuracy` | ≥ 95% | Off-topic queries rejected, real ones accepted |
| `retrieval_recall` | info only | Expected ticket is in the top 3 retrieved |
| `jira_recall` | ≥ 80% | Expected ticket is shown after the gate |
| `forbidden_jira_rate` | ≤ 10% | A wrong-engine ticket is shown |
| `no_runbook_clean_rate` | ≥ 66% | Engines with no runbook (MongoDB, Redis, Kubernetes) get no tickets |
| `standard_precision` | ≥ 80% | Attached playbooks are acceptable |
| `standard_recall` | ≥ 70% | When a required playbook was retrieved, the gate attached it |
| `standard_attach_rate` | info only | Share of valid queries that got any playbook |
| `jira_top1_rate` | info only | Expected ticket is ranked first among the 3 shown to the gate |
| `forbidden_top1_rate` | info only (lower is better) | A wrong-engine ticket is ranked first in a trap case |
| `standard_top1_rate` | info only | An acceptable playbook is ranked first |

The three `*_top1_rate` metrics measure ranking, which is what a reranker changes; the gate metrics measure decisions. On 2026-12-04 the bge-reranker-v2-m3 cross-encoder raised `jira_top1_rate` from 92.9% to 100% and cut `forbidden_top1_rate` from 50% to 16.7%, while gate metrics stayed within run-to-run variance (Claude 6/6, Gemini 5/6 with the same `scope_accuracy` failure). Since 2026-12-06 the reranker is on by default: default results files are reranked, and `RERANKER=off` runs go to a `-norerank` file compared against the default baseline. (Results before that date used the opposite convention: a `-bge` suffix for reranked runs.) Results and the reranker design are in [`rerankers-explained.md`](rerankers-explained.md).

**Current Docker baselines (2026-12-06, 47 cases including 16 held-out, engine filter on, gate prompt with the E-006/E-007 changes, Gemini pinned to `gemini-3.5-flash-lite`).** Gemini shows 2 runs (a third hit the free-tier daily quota); Claude shows 3 runs. The committed `evals/results/latest-docker.json` is the second Gemini run, `latest-docker-claude.json` the third Claude run:

| Metric | Threshold | Gemini flash-lite (2 runs) | Claude Haiku 5.5 (3 runs) | Held-out subset: Gemini / Claude |
| :--- | :--- | ---: | ---: | ---: |
| Scope accuracy | ≥ 95% | 97.9%, 97.9% | 97.9%, 100%, 100% | 100% / 100% |
| Jira recall | ≥ 80% | 100% | 100% | 100% / 100% |
| Wrong-engine ticket shown | ≤ 10% | 0% | 0% | 0% / 0% |
| Standard precision | ≥ 80% | 84.4%, 87.1% | 95.8%, 88.0%, 100% | 75% / 90–100% |
| Standard recall | ≥ 70% | 100% | 100% | 100% / 100% |
| Playbook attached (info) | | 82.0%, 79.5% | 61.5%, 62.5%, 55.0% | 85.7% / 71.4% |
| Tests passed | | 6 / 6 in both runs | 6 / 6 in all 3 runs | |

After the E-014 label fix (`hold2-hnsw`, below), one more run each, and these are now the committed `latest-docker.json` and `latest-docker-claude.json`: Gemini scope 100%, standard precision 87.5% (held-out 83.3%), attached 80.0%; Claude 100% on every gated metric including held-out playbooks, attached 57.5%. Gemini's remaining wrong playbooks are `norun-mongo`, `norun-redis` and `hold2-oracle` (E-007b) and `hold2-mysql-blocked`.

- **Retrieval, the engine filter and the gate's ticket and scope decisions generalize:** on the 16 unseen held-out cases, both providers got scope and tickets 100% right.
- **Playbooks are the weak spot.** On the held-out cases Gemini attached a wrong playbook in the same 3 cases in both runs: the performance playbook for an Oracle `ORA-01555` question (engine-specific playbook on another engine; now removed before the gate by the playbook engine filter, E-007b), the security playbook for a MySQL "host is blocked" connection error, and the performance playbook for a slow pgvector index build. Claude made only the last one; that label was too strict and was fixed (E-014, below).
- **Still open on the older cases:** Gemini rejects the Kubernetes question as off-topic in both runs (Claude did once too) and still attaches the performance playbook to MongoDB.
- **History:** the E-006/E-007 gate prompt change and its 3-run A/B test are below, under "Gate prompt changes".
- **The bge reranker no longer adds measurable value (E-012, Claude, 3 runs each).** With the engine filter on, ranking is already perfect without it (expected ticket first 100%, wrong-engine ticket first 0%), and gate metrics with the reranker (scope 100%, playbook precision 95.5–95.8%) sit inside the no-reranker spread. The filter now delivers the wins the reranker used to (see `docs/rerankers-explained.md`); the reranker still costs about 0.5 s per query and a 2 GB model. The Gemini side of this comparison is still to run. **Superseded on 2026-12-06:** on the 22-ticket data (E-020) the reranker fixed a near-duplicate ordering (expected ticket first 97.1% → 100%) and is now on by default; see `docs/rerankers-explained.md` section 4.
- **Pinecone matches Docker (E-011, Claude, 1 run on 47 cases):** every threshold passes, scope 100%, ticket recall 100%, playbook precision 95.5%. Pinecone on Gemini and Aurora on the 47-case set are still to run.
- **Both providers vary between identical runs.** Expect 2–3 cases to move between runs; judge prompt changes on several runs, not one.

**Previous baselines (2026-12-03, 25 cases, top-3 playbook retrieval).** Pinecone and Aurora results files are still these; Docker was re-run on the 31-case set above:

| Metric | Threshold | Gemini Docker | Gemini Pinecone | Gemini Aurora | Claude Haiku 5.5 (all 3 backends) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Scope accuracy | ≥ 95% | 96% | 96% | 96% | 100% |
| Jira recall | ≥ 80% | 100% | 100% | 100% | 100% |
| Wrong-engine ticket shown | ≤ 10% | 0% | 0% | 0% | 0% |
| Standard precision | ≥ 80% | 88.2% | 88.2% | 82.4% | 100% |
| Standard recall | ≥ 70% | 100% | 100% | 100% | 100% |
| Playbook attached (info) | | 89% | 89% | 89% | 45% |
| Tests passed | | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |

- **Top-3 playbook retrieval.** The standards search now returns 3 candidates and the gate picks one or none. Playbook similarity scores sit in a narrow band, and the right playbook was ranked 2nd or 3rd for queries like "too many clients" and "connection slots reserved". Before this change, a Gemini run on Pinecone failed standard precision (78.6%).
- **Gemini over-attaches.** With 3 candidates it attaches a playbook to almost every valid query, and in every run it wrongly gives the performance playbook to a pg_wal disk-space query and a playbook to a MongoDB query. Claude attaches only when the playbook's scope fits. All Gemini calls in these runs were answered by its fallback models (`gemini-3.5-flash-lite`, a few `gemini-3.1-flash-lite`).
- **Aurora's playbook embeddings differ slightly from Docker's and Pinecone's** (same text, cosine similarity about 0.98 between copies), so near-tied playbooks rank in a different order there. That explains Gemini's lower precision on Aurora. Ticket retrieval is identical on all three backends.

**History: results before and after one gate-prompt change (docker backend, top-1 playbook retrieval):**

| Metric | Threshold | Gemini before | Gemini after | Claude Haiku 5.5 before | Claude Haiku 5.5 after |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Scope accuracy | ≥ 95% | 96% | 96% | 100% | 100% |
| Jira recall | ≥ 80% | 100% | 100% | 100% | 100% |
| Wrong-engine ticket shown | ≤ 10% | **16.7% ❌** | 0% * | 0% | 0% |
| Standard precision | ≥ 80% | **78.6% ❌** | 91.7% | 100% | 100% |
| Standard recall | ≥ 70% | 100% | 100% | 75% | **100%** |
| Tests passed | | 4 / 6 | **6 / 6** | 6 / 6 | **6 / 6** |
| Time / cost for 25 cases | | ~7 min / free tier | ~3 min / free tier | ~1 min / $0.006 | ~1 min / < $0.01 |

"Before" is the original gate prompt; "after" tells the gate to attach a playbook whenever the symptom is within the scope the playbook lists. Both columns are scored with the same labels. Claude results are at effort `medium`; at `low` its recall went from 88% to 100%, with all thresholds passing in both runs.

- **The prompt change fixed Claude's playbook recall** (75% → 100%) without any loss of precision.
- **\* Gemini's wrong-engine fix is probably luck, not the prompt.** The change didn't touch the Jira rule, and in both Gemini runs every gate call was answered by the fallback model `gemini-3.5-flash-lite`, because the primary models returned errors. A single case (MySQL `ERROR 1146` shown the PostgreSQL ticket DBRE-184) flips this metric between 0% and 16.7%. Repeat runs are needed before claiming a fix; the engine metadata filter on the roadmap is the structural fix.
- **Gemini still over-attaches playbooks**, e.g. the performance playbook for a "too many clients" error.

The labels distinguish `required_standards` (the playbook's own text names the symptom's category, so the gate must attach it; this drives standard recall) from `acceptable_standards` (also harmless to attach; this drives standard precision). An earlier version had only one list, which made recall count loosely related playbooks as mandatory.


**Experiment (2026-12-04): held-out cases and a technology-aware playbook rule (parked).**

The gate's playbook rule was changed to also require the playbook to "apply to the database technology or platform the symptom is about", because Gemini kept attaching the MySQL/PostgreSQL performance playbook to a MongoDB question. Before running it:
- **One label was corrected.** `norun-redis` no longer accepts `STD-PERF-02`: its steps are MySQL and PostgreSQL commands, the same reason `norun-mongo` accepts nothing. This made the eval stricter (Gemini had been attaching it in every run).
- **Six held-out cases (`hold-*`) were written first and never used for tuning**: network and backup playbooks on covered engines, a network problem on MongoDB, Cassandra, Elasticsearch, and PostgreSQL replica lag.

Results on Gemini flash-lite (same labels and held-out cases; Claude was unchanged by the rule):

| | Old rule (2 runs) | New rule (1 run) |
| :--- | ---: | ---: |
| Wrong playbook attached | 2 and 4 | 1 |
| Correct (optional) playbook dropped | 0 and 0 | 2 |
| Valid question rejected as off-topic | 2 and 2 | 3 |

- **The rule fixed the case it was written for (`norun-mongo`) but not its twin (`norun-redis`).** That is overfitting, and the held-out cases are what exposed the side effects.
- **Decision: reverted, not rejected.** It trades fewer wrong playbooks for fewer correct ones, which is a product decision, and one run per side is within the 2–3 case run-to-run noise. Re-run with 3 runs per side before adopting it.
- **Lesson on variance.** Earlier the same day, Gemini's attach rate swung from 50% to 89% between runs. The cause was a silent model fallback under rate limits, not LLM randomness (see section 2), which is why evals now pin `GEMINI_MODEL`.

**Next steps:**
- Stop Gemini attaching the performance playbook to MongoDB, Redis and the pg_wal question (still 2/3 runs after E-007).
- Re-run Pinecone and Aurora on the 47-case set to refresh their baselines.
- Re-seed Aurora's playbooks so its embeddings match Docker and Pinecone.
- Run each provider 3 times and report the spread, so single-case flips (like Gemini's `ERROR 1146`) aren't mistaken for fixes.
- Grow the set to about 50 cases.
- Add the LLM-as-judge faithfulness check (planned, see section 2) for the synthesized answer.
- Run the suite in GitHub Actions.

### Engine filter (E-005, 2026-12-05)

Tickets for a different database engine are now dropped before the gate when the symptom names one engine. Retrieval only, on the 6 wrong-engine trap cases (Docker):

| | Wrong-engine ticket ranked first | Wrong-engine ticket in the top 3 |
| :--- | ---: | ---: |
| Filter off | 3/6 | 6/6 |
| Filter on | 0/6 | 0/6 |

Gate eval with the filter on, Docker, one run each: Claude passes every threshold (scope 100%); Gemini flash-lite matches its baseline exactly, including the existing `scope_accuracy` failure (93.5%, the Kubernetes and Elasticsearch rejections tracked as E-006). The one case that flipped on both providers is the intended fix: `hold-lag-pg`, an Aurora PostgreSQL replica-lag question, was shown the MySQL ticket `DBRE-118` before and no ticket now. Before the filter, the gate had to reject a wrong-engine candidate in every trap case; now it never sees one.

### Gate prompt changes (E-006, E-007, 2026-12-06)

Two edits to the gate prompt: rule 1 now decides scope from the query alone, before the candidates, and counts any technical problem with a database, data store or the infrastructure around it as in scope (naming no specific technology); rule 2 adds that a playbook whose steps are commands for specific engines applies only to those engines, while engine-independent playbooks (network, backup, security) can apply to any. This is the parked 2026-12-04 rule plus that exception, which the earlier version lacked. Gemini flash-lite, Docker, 3 runs per side (A = old prompt, B = new):

| | A (3 runs) | B (3 runs) |
| :--- | ---: | ---: |
| Scope accuracy | 93.5%, 93.5%, 93.5% | 96.8%, 96.8%, 100% |
| Standard precision | 81.8%, 85.7%, 85.7% | 85.7%, 100%, 81.0% |
| Playbook attached | 91.7%, 87.5%, 87.5% | 84.0%, 68.0%, 80.8% |
| Wrong playbook (count over 3 runs) | 10 | 7 |
| Acceptable playbook dropped (count over 3 runs) | 0 | 1 |
| Tests passed | 5/6 every run | 6/6 every run |

- Fixed: `hold-elastic` (scope 0/3 → 3/3), `hold-cassandra` (wrong playbook 3/3 → 0/3). Improved: `norun-k8s` (scope 0/3 → 1/3), `norun-mongo` (wrong playbook 3/3 → 2/3).
- Unchanged: `norun-redis` and `para-205` (wrong playbook 2/3 each).
- New one-off slips: `bench-q1` got `STD-SEC-05` once; `hold-net-pg` lost its `STD-NET-03` once.
- The lower attach rate is mostly good: the metric counts any attached playbook, so fewer wrong ones lower it, and newly in-scope questions with no playbook add to the denominator.
- Claude, one run on B: every threshold passes, scope 100%, precision 93.3%.
- Caveat: the held-out cases informed this prompt (they showed the earlier rule's side effects), so they are no longer fully held out. New held-out cases are needed before the next prompt change.

### New held-out cases (E-013, 2026-12-06)

The 6 `hold-*` cases shaped the E-006/E-007 prompt, so they were no longer held out. They now carry `"holdout": false` and a `holdout_retired` note, and stay in the set as ordinary cases. 16 new `hold2-*` cases were written from the ticket and playbook texts alone, before any run, across all five groups (7 in-domain, 3 cross-engine, 4 no-runbook, 2 off-topic), and include engines the gate had not seen (Oracle, SQL Server, DynamoDB). Each row records `holdout`, and every run prints and saves the held-out subset's metrics (`holdout_metrics` in the results file).

Rules for keeping them held out: never change the prompt because of a `hold2-*` failure; when a prompt change is informed by them, retire them the same way and write new ones. Fixing a label is allowed only with a stated reason, and the change is recorded here.

First results are in the baselines table above.

**Label fix (E-014, 2026-12-06): `hold2-hnsw` now accepts STD-PERF-02 (not required).** It listed no acceptable playbook, but both providers attached the performance playbook on every backend, whose text covers "slow queries" and `CREATE INDEX CONCURRENTLY`. The two other HNSW index-build cases, `para-159` and `bench-q3`, already accept STD-PERF-02 for the same ticket (DBRE-159), so the empty label was an inconsistency in the set, not a gate error. The prompt was not changed, so the case stays held out.

### Playbook engine filter (E-007b, 2026-12-06)

The prompt rule from E-007 ("a standard whose steps are commands for specific database engines applies only to those engines") left Gemini attaching the performance playbook to MongoDB, Redis and Oracle symptoms. Instead of another prompt change, the engine filter now covers playbooks too: STD-CONN-01 and STD-PERF-02 carry `engines: ["mysql", "postgres"]` in their metadata, and when the symptom names exactly one other engine they are dropped before the gate. Network, backup and security playbooks have no `engines` list and still apply to any engine. The prompt is unchanged.

The held-out case `hold2-oracle` (ORA-01555, the performance playbook attached in both Gemini runs) informed this change, so its result after the change is not independent evidence. The cases that test it are `norun-mongo`, `norun-redis` (older, not held out) and `hold2-oracle`.

Two limits stay documented: a symptom that names no engine (for example "the data volume on the primary is full") gets no filtering, and "Host is blocked" on MySQL gets the security playbook, which is a category mistake rather than an engine one, so this filter can't fix it.

Results (one run each, 47 cases): Claude on Docker 100% on every gated metric (held-out playbook precision 100%); Claude on Pinecone 100% playbook precision, scope 97.9% (`norun-k8s` rejected as off-topic, a known Claude flip on a query with no engine). Gemini, where the problem was, is still to be measured (free-tier quota).

### Richer seed data and `seed.py` (E-020, 2026-12-06)

The sample data moved out of the assistant into `seed_data.py` and is loaded by `seed.py`. It grew from 10 tickets and 5 playbooks to **22 tickets and 8 playbooks**, written like real Jira tickets (description, root cause, resolution, comments, status) and Confluence pages (overview, how to diagnose, pre-implementation, implementation, post-implementation). The 10 original tickets and 5 playbooks keep their original text as the resolution and overview, so the change adds detail without changing what they say.

**How the data was written, to keep the evals honest:**
- New tickets only cover topics that no existing case tests. Many cases deliberately ask about something with *no* runbook (MySQL `DELETE` without `WHERE`, `ERROR 1040`, `ERROR 1146`, MySQL deadlocks, "Host is blocked", MongoDB, Redis, Oracle); a new ticket on those topics would have removed their purpose.
- No seed text reuses wording from a held-out query. A first draft did (for example "PKIX path building error" and the "invoices" table), and was reworded before any run.
- All labels were set from the playbook and ticket texts **before** the first run.

**Label changes:** the three new playbooks (storage and capacity STD-CAP-06, schema changes STD-CHG-07, version upgrades STD-UPG-08) explicitly cover some existing symptoms, so they were added as acceptable playbooks: `para-205` (pg_wal filling the disk, CAP-06; this was a documented limit), `para-184` and `xeng-1146` (missing table after a migration, CHG-07). Three held-out cases changed for the same stated reason and carry a `label_change` note: `hold2-hnsw` (disk filling, CAP-06), `hold2-relation` (missing table after a migration, CHG-07) and `hold2-restore-pg` (failed migration, CHG-07). `para-205` also forbids the new MySQL binlog ticket DBRE-267.

**New cases:** 14 `seed-*` cases, one per new ticket plus two MySQL-vs-PostgreSQL traps (an `ALTER TABLE` blocking queries on MySQL must not show the PostgreSQL rewrite ticket; a MySQL implicit-cast scan has no MySQL ticket and must not show the PostgreSQL one). They are not held out, because they were written together with the data.

**Seed fingerprint:** every record carries `SEED_FINGERPRINT`, the evals refuse to run on a store that is empty or holds other seed data, and the results file records the fingerprint. This is the check that was missing when Aurora turned out to hold records seeded before E-004.

**Results, Claude on Docker (61 cases, one run):** every threshold passes; scope, ticket recall and wrong-ticket rate are perfect; playbook precision 97.6% (one miss: the network playbook for a MongoDB replica-set election problem, `norun-mongo`); held-out cases 100% on every metric. All 14 new cases show the expected ticket. The new playbooks are now attached where they apply, including `para-205` (pg_wal), which no playbook covered before. One realistic side effect: for `ERROR 1205 Lock wait timeout` (`bench-q2`) the new metadata-lock ticket DBRE-258 now ranks first in retrieval (it mentions `lock_wait_timeout`), so ticket top-1 dropped to 97.1%, but the gate still showed only the right ticket, DBRE-104.

**Results, Claude on Pinecone (61 cases, one run):** 100% on every gated metric, held-out included; the same `bench-q2` ranking effect (ticket top-1 97.1%). Gemini runs and the Aurora re-seed are still to do.

---

## 1b. Where in the pipeline each eval measures (component vs end-to-end)

**Component eval**: scores one stage (or a few stages together) against known right answers, e.g. "was the right ticket retrieved?". **End-to-end eval**: scores the final answer the user sees, e.g. "was the answer correct and grounded?". This repo's golden eval is a **component eval of the retrieval-and-gate part** (search, engine filter, reranker, gate together, scored at two points). The final AI answer (Section 2) is **not** scored here; end-to-end answer quality has only been measured in the separate benchmarks.

### The pipeline and which eval covers each stage

| # | Stage (function) | What could go wrong | Covered by | Metric(s) |
|---|---|---|---|---|
| 1 | Vector search: `query_candidates()` → `query_vector_db()` (hybrid on `kb_tickets`, dense on `kb_documents`) | right ticket not among the candidates | golden eval: `evals/test_triage_gate.py` (`eval_run()`, `compute_metrics()`) on `evals/triage_golden.json`; ai-benchmarks `paraphrase-retrieval` | `retrieval_recall` (expected ticket in the candidates the gate sees); paraphrase: hit@1, hit@3, MRR, all@5 |
| 2 | Engine filter: `detect_engine_family()`, `filter_by_engine()` (inside `query_candidates()`) | wrong-engine ticket kept, or right one dropped | golden eval (trap cases in the `forbidden_jira` field); unit tests `tests/test_incident_session.py` (`test_engine_detection_and_filter`, `test_engine_filter_drops_engine_specific_playbooks`) | `forbidden_top1_rate`, `forbidden_jira_rate` |
| 3 | Cross-encoder reranker: `rerank_with_cross_encoder()` (`helper/reranker_helper.py`) | right ticket not ranked first | golden eval (ranking metrics read after reranking); ai-benchmarks `reranker-eval` (`eval_rerankers.py`: `main()`, `rerankers.py`: `build()`, `timed()`, on its own copy of `triage_golden.json`) | `jira_top1_rate`, `standard_top1_rate`; reranker-eval: right-first rate per reranker, latency |
| 4 | Pydantic gate: `check_relevance()` → `build_gate_prompt()`, `check_relevance_hand_built()` / `check_relevance_langchain()` (`RelevanceCheck`) | off-topic accepted, wrong ticket approved, wrong or no playbook attached | **golden eval (main purpose)**: the gate's decisions against the labels | `scope_accuracy`, `jira_recall`, `forbidden_jira_rate`, `no_runbook_clean_rate`, `standard_precision`, `standard_recall`, `standard_attach_rate` |
| 5 | Section 1, internal references: `compose_internal_references()`, `detect_stale_records()` | text rewritten, warnings missing | unit tests only (deterministic, no LLM): `tests/test_incident_session.py` (`test_detect_stale_records`, `test_sources_reprints_section_1`) | pass / fail |
| 6 | Section 2, AI guidance: `IncidentSession.generate_first_guidance()` (+ `redact_secrets()` for web search) | wrong, unsupported or off-topic advice | **not evaluated in this repo**; redaction and the web-search plumbing are unit-tested (`test_redact_secrets_*`, `test_first_guidance_with_web_search_redacts_and_lists_sources`) | none yet |
| 7 | Section 3, follow-ups: `IncidentSession.route_input()` and its command methods | history lost, records leaking into the LLM | unit tests with a fake LLM (`test_follow_up_question_carries_the_conversation`, `test_compare_*`, `test_history_is_trimmed_but_keeps_the_first_exchange`) | pass / fail (mechanics only, not answer quality) |

How the golden eval scores two points of one run: `eval_run()` calls `run_retrieval_and_gate()` per case and records `retrieved_jira` / `retrieved_standards` (**after search, engine filter and reranker**, stages 1–3) and `shown_jira` / `attached_standard` (**after the gate**, stage 4). `compute_metrics()` turns them into the metrics above; `evals/compare_baseline.py` (`print_comparison()`) compares a run with the committed `evals/results/latest-<target>[-claude].json`. Saved comparison runs: `evals/results/comparisons/`.

### Recall, in short

**Recall** = right answers returned / all right answers that exist ("did we find them?"). Retrieval is scored as **recall@k**: is the right record inside the top k the next stage sees? Example, expected `DBRE-104` and `DBRE-258`: top 3 `[104, 258, 276]` → 1.0; `[104, 192, 276]` → 0.5 (fractional) or 0 (all-or-nothing); then average over the cases that **have** expected IDs (34 for tickets, 46 for playbooks; off-topic and no-runbook cases are excluded and scored by other metrics). This repo scores tickets **all-or-nothing** (every expected ID in the top k) and playbooks **any acceptable one**. Its partner is **precision** (of what we returned, how much is right): returning more raises recall and lowers precision, so both are read at a fixed k. Recall is checked first because nothing after search (reranker, gate, LLM) can recover a record that was never retrieved. Here it appears twice: `retrieval_recall` (after search) and `jira_recall` (after the gate); comparing them shows where a ticket was lost.

### End-to-end and judge evals (separate repos)

| Benchmark | Repo and files | Stage | What it measures |
|---|---|---|---|
| `sentence-window-size` | ai-benchmarks (private); public copy `github.com/sibashish/sentence-window-benchmark`. `run_benchmark.py` (`main()`, `build_tree()`, `automerge_units()`, `fill()`), `ask.py` (`run()`), `judge.py` (`answer()`, `judge_context()`, `judge_correct()`, `judge_link()`, `judge_answer_relevance()`), data `data/docs.jsonl`, `data/questions.json` | **end-to-end**: storage strategy → retrieval → answer | context relevance, groundedness, answer relevance (the RAG triad) plus correctness and "said can't tell", at equal token budgets |
| `rag-triad-judges` | ai-benchmarks: `judges.py` (`build_prompt()`, `judge_row()`), `run_judges.py` (`main()`, `summarize()`, `consistency()`), data `data/rows.jsonl` (built by `data/build_rows.py`) | the **judges themselves** (meta-eval) | how often each judge model labels context relevance, groundedness and answer relevance correctly, how consistent it is, and what it costs |
| `paraphrase-retrieval` | ai-benchmarks: `run_eval.py` (`rank_bm25()`, `rank_dense()`, `fuse_rrf()`, `rerank_with_cross_encoder()`, `score_query()`, `evaluate_strategy()`), data `data/docs.json`, `data/tickets.json`, `data/queries.json` | retrieval only (component) | hit@1, hit@3, MRR, all@5 per question style (formal, casual, terse, symptom, indirect, error, jargon) |
| `reranker-eval` | ai-benchmarks: `eval_rerankers.py`, `rerankers.py`, data `triage_golden.json`, `data/` | reranker only (component) | right ticket first, per reranker (none, bge-v2-m3, bge-base, Gemini listwise), latency |
| `vectordb-speed` | ai-benchmarks: `benchmark.py` (`run_once()`, `benchmark()`) | retrieval latency (not quality) | seconds per query on docker, Aurora, Pinecone |

### Planned evals for dbre-incident-agent: one eval per stage

The golden eval measures stages 1–4 at two points inside one function. The plan (tracker E-027) splits them into **one eval per stage**, so a drop can be traced to the stage that caused it:

| Eval (`evals/stage_evals/`) | Stage it scores | Metrics | LLM? |
|---|---|---|---|
| `eval_retrieval()` **done 2026-12-11** (`retrieval_eval.py`; run `python -m evals.stage_evals.retrieval_eval`) | search + engine filter (`query_candidates()`) | recall@k, hit@1, MRR, forbidden@1 (tickets and playbooks) | no |
| `eval_reranker()` | cross-encoder (`rerank_with_cross_encoder()`) | hit@1 and MRR before vs after, recall@9, cases fixed / broken, latency | no |
| `eval_gate()` | Pydantic gate (`check_relevance()`) on fixed candidates | scope accuracy, ticket precision / recall, forbidden rate, no-runbook clean rate, playbook precision | yes |
| `eval_final_answer()` | Section 2 answer (`generate_first_guidance()`) | answer relevance, correctness vs a reference answer, groundedness, judged by a second LLM; judge checked against hand labels | yes |
| `run_eval_report()` | all of the above | one table per stage, vs the previous run; names the first stage that got worse | — |

Each eval is first written by hand as a learning exercise: the specs (inputs, metrics, function signatures, expected numbers) and a plain-language walkthrough of how the `eval_retrieval()` functions fit together (`load_golden_cases()` → `eval_retrieval()` calling `query_candidates()`, `to_ranked_ids()`, `score_ranking()` → `summarize_retrieval()` → `display_retrieval_report()`, tied together by `main()`) are kept in my private study notes (`eval-exercises.md`); the finished code lands in `evals/stage_evals/`.

First result of `retrieval_eval.py` on the 61 cases (2026-12-11): tickets recall@3 100%, hit@1 97.1%, MRR 0.985; playbooks 100% / 82.6% / 0.909; forbidden ticket first 0% of 13; unit tests `tests/test_stage_evals.py` (5). Reference numbers today (Docker, seed `b55aab62c421`, no LLM): tickets after search recall@3 100%, hit@1 97.1%, MRR 0.985; after the reranker hit@1 100%, MRR 1.000 (it fixes `bench-q2`); playbooks hit@1 82.6%, MRR 0.909.

### Gaps and what's planned

- **Section 2 answers are not scored.** Plan (tracker E-022): the triad judges from `rag-triad-judges` as a LangSmith evaluator on the golden queries, with correctness, so the assistant gets an end-to-end score.
- **Paraphrase questions through this pipeline**: run the 39 `paraphrase-retrieval` questions through `run_retrieval_and_gate()` (own schema, e.g. `eval_paraphrase`), scored per question style; planned after refactor step 3.
- Follow-up answers and web-search answers: no quality eval yet; only their mechanics are unit-tested.

## 2. Lessons from running these evals

- **Pin everything that affects results.** Record the model actually used, the prompt version, and the backend. In this repo the Gemini fallback chain used to let a run silently switch models when a rate limit hit: on 2026-12-04, two Docker/Pinecone runs were half answered by `gemini-3.5-flash` instead of `gemini-3.5-flash-lite`, and their playbook attach rate dropped to 50% and 74% (vs 84–90% on flash-lite). That looked like LLM randomness but was a model switch. The eval now pins `GEMINI_MODEL` (default `gemini-3.5-flash-lite`) and records it as `llm_model` in the results.
- **Measure both sides of every filter.** A gate that rejects almost everything scores perfectly on precision and on wrong-document leaks. Pair every "did it let bad things through?" metric with a "did it keep the good things?" metric. This repo learned it the hard way: Claude scored 100% standard precision while attaching only half the correct playbooks, until `standard_recall` was added. Effort level didn't change that (50–58% at `low`/`medium`/`high`); a clearer gate prompt and corrected labels did.
- **Cache what doesn't change.** The eval queries are fixed, so their embeddings are too. This repo caches embeddings on disk (`.cache/embeddings.sqlite3`): after the first run, repeat runs make no embedding calls, and any difference between runs can only come from the gate. Delete `.cache/` or set `EMBEDDING_CACHE=off` to force fresh embeddings.
- **Cost and time.** This repo's 25 cases make ~50 LLM calls and take about 7 minutes. Keep a small, fast suite for every PR and a large one for nightly or pre-release runs.

**Planned:** an LLM-as-judge check on the synthesized answer (faithfulness, answer relevance). Nothing evaluates the final answer yet; the gate evals only check retrieval decisions.

---

## 3. Running the eval manually (step by step)

Run every command from the repo root: `pytest.ini` adds the root to the import path, and the Aurora certificate path is relative.

### Step 1: Set up the environment (once)

```bash
cd ~/projects/ai-agentic-workflows
source .venv/bin/activate
pip install -r requirements.txt        # includes pytest
cp .env.example .env                   # only if .env doesn't exist yet
```

In `.env`, `GEMINI_API_KEY` is always required, because embeddings use Gemini even when Claude runs the gate. For a Claude run, also set `ANTHROPIC_API_KEY` (API credit from platform.claude.com, billed separately from a Claude Pro/Max subscription). Then set the variables for the backend you'll test:

| Backend | Variables |
| :--- | :--- |
| `docker` | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DB_HOST`, `DB_PORT` |
| `pinecone` | `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` |
| `aurora` | `AURORA_DB_HOST`, `AURORA_SECRET_ARN`, plus valid AWS credentials |

### Step 2: Start the backend

**Docker (default):**

```bash
docker compose up -d postgres-pgvector
docker ps --filter name=consensus_pgvector     # should show "Up"
```

**Aurora:** refresh credentials and start the cluster. It takes about 5–10 minutes to become available, and you should stop it afterwards.

```bash
awsrefresh
aws rds start-db-cluster --db-cluster-identifier fde-pgvector-dev
aws rds describe-db-clusters --db-cluster-identifier fde-pgvector-dev \
  --query 'DBClusters[0].Status' --output text     # wait for "available"
```

**Pinecone:** nothing to start; the index is serverless.

### Step 3: Seed the stores with the current seed data

The eval only *searches*, and it refuses to start unless both stores hold the current `seed_data.py` records (same count and same `SEED_FINGERPRINT`). Seed once per backend, and again with `--reset` after `seed_data.py` changes:

```bash
python seed.py --db-target docker --check     # empty / stale / current
python seed.py --db-target docker --reset     # or aurora / pinecone
```

The fingerprint is saved in the results file as `seed_fingerprint`, and the baseline comparison prints a note when it differs from the baseline's.

### Step 4: Run the eval

```bash
RUN_EVALS=1 pytest -s                                  # docker + Gemini (pinned to gemini-3.5-flash-lite), ~2–3 min
RUN_EVALS=1 GEMINI_MODEL=gemini-3.5-flash pytest -s    # measure a different Gemini model (keep its results apart from the baseline)
RUN_EVALS=1 EVAL_DB_TARGET=pinecone pytest -s          # Pinecone
RUN_EVALS=1 EVAL_DB_TARGET=aurora pytest -s            # Aurora
RUN_EVALS=1 LLM_PROVIDER=claude pytest -s              # Claude as the gate LLM (~1 min, < $0.01 on Haiku)
RUN_EVALS=1 LLM_PROVIDER=claude CLAUDE_EFFORT=high pytest -s   # Claude at a different effort level
RUN_EVALS=1 pytest -s -k forbidden                     # report one test (the fixture still runs every case)
```

- `RUN_EVALS=1` is required. Without it, the tests are **skipped** and no API calls are made.
- `-s` shows the printed report. Without it, pytest hides the metrics table and the MISS lines.
- Plain `pytest` (no flag) is safe to run any time; it just reports 6 skipped tests.
- Variables set on the command line override `.env`, so `LLM_PROVIDER=claude` works even if `.env` says `gemini`.

### Step 5: Read the output

```
=== RelevanceCheck Gate Eval [docker | gemini] — 25 cases ===
  scope_accuracy           96.00%  (min 0.95)
  retrieval_recall         100.00%
  jira_recall              100.00%  (min 0.8)
  forbidden_jira_rate      0.00%  (max 0.1)
  no_runbook_clean_rate    100.00%  (min 0.66)
  standard_precision       84.62%  (min 0.8)
  standard_recall          100.00%  (min 0.7)
  standard_attach_rate     68.42%
  MISS para-142     valid=True retrieved=[...] shown=['DBRE-142'] expected=['DBRE-142'] std=STD-PERF-02
  MISS bench-q1     valid=True retrieved=[...] shown=['DBRE-142'] expected=['DBRE-142'] std=STD-SEC-05
  MISS norun-k8s    valid=False retrieved=[...] shown=[] expected=[] std=None
6 passed in 129.09s
```

Read it top to bottom:

1. **Header `[docker | gemini]`:** confirms which backend and LLM provider you tested.
2. **Pass/fail line at the bottom:** `6 passed` means every threshold held. A failure shows `FAILED test_<metric>` with the value that missed.
3. **Each metric against its threshold** (`min` = must be at least, `max` = must be at most). Values without a threshold (`retrieval_recall`, `standard_attach_rate`) are for information.
4. **Where a problem sits: retrieval or gate.** Compare `retrieval_recall` with `jira_recall`:
   - `retrieval_recall` < 100%: vector search didn't return the right ticket. Fix retrieval (search mode, `top_k`, embeddings), not the prompt.
   - `retrieval_recall` = 100% but `jira_recall` lower: retrieval found it and the gate dropped it. Fix the gate prompt.
5. **MISS lines: one per case that went wrong.** Read them as:
   - `valid=` the gate's in-scope decision
   - `retrieved=` what vector search returned
   - `shown=` the tickets that survived the gate
   - `expected=` what the label says should be shown
   - `std=` the playbook the gate attached

   Then decide: is the **system** wrong (fix code or prompt) or the **label** wrong (fix `evals/triage_golden.json`)? Change a label only if it's wrong on its own merits, never just to make a test pass.
6. **Repeat offenders vs one-offs.** A case that misses every run (e.g. `para-142`) is a real weakness. A case that misses in some runs (e.g. `bench-q1`) shows run-to-run variance; see Step 7.
7. **Run time.** A run much slower than usual (Gemini: more than ~10 s per case) means models were failing and falling back. Check Step 6 before trusting the numbers.

### Step 6: Check which model actually answered

Both wrappers silently fall back to other models on errors (Gemini to smaller models, Claude from Haiku to Sonnet), and a different model gives different answers. The eval pins Gemini to one model (`GEMINI_MODEL`, recorded as `llm_model` in the results), so a Gemini rate limit is retried on the same model (waits of 2, 5, 10 and 20 seconds; the free tier allows about 15 requests a minute) and only fails the run if it persists, instead of switching models; Claude is not pinned. Check right after the run. A run makes one gate call per case, so the last 25 successful calls are this run:

```bash
# Which model answered each call in the last run
grep -E "(gemini|claude)_helper \| model=.* \| latency=" gemini_telemetry.log | tail -25 | grep -o "model=[^ ]*" | sort | uniq -c

# Why models failed (ServerError = 5xx overload, ClientError = usually 429 quota / rate limit)
grep "Falling back" gemini_telemetry.log | tail -60 | grep -oE "model=[^ ]+ failed .*\(([A-Za-z]+)\)" | sed -E 's/ after [0-9]+ms//' | sort | uniq -c
```

What to look for:

- **All calls from the first model in the chain** (`gemini-3.8-flash` or `claude-haiku-5-5`): the run measures that model, so it's comparable with other runs on the same model.
- **Calls from fallback models**, e.g. `22 model=gemini-3.5-flash-lite` and `3 model=gemini-3.1-flash-lite`: the run measures a mix of smaller models. Note it next to the results, and don't compare it directly with a run that had a different mix.
- **Mostly `ClientError` failures:** usually your Gemini free-tier quota. Check limits in Google AI Studio, space out runs, or re-run later.

Claude lines also show `effort=` and `stop=`; `stop=end_turn` is a normal finish. Each Claude run since 2026-12-03 was answered entirely by `claude-haiku-5-5`.

To count calls by time instead (the log is cumulative across runs), filter by the start time, e.g. `grep "^2026-12-03 14:"`, or move the old log aside before a run: `mv gemini_telemetry.log gemini_telemetry.$(date +%F-%H%M).log`.

### Step 7: Compare with the baseline

**Where the baseline is.** A *baseline* is the reference run that later runs are compared with. In this repo it isn't a separate file: it's **the version of the results file committed in git**. Every run overwrites the file on disk, so until you commit, the disk copy is "this run" and git holds "the baseline".

| Run | Results file on disk (overwritten by every run) | Baseline (committed version) |
| :--- | :--- | :--- |
| Gemini on Docker | `evals/results/latest-docker.json` | `git show HEAD:evals/results/latest-docker.json` |
| Claude on Docker | `evals/results/latest-docker-claude.json` | `git show HEAD:evals/results/latest-docker-claude.json` |
| Gemini / Claude on Pinecone | `latest-pinecone.json` / `latest-pinecone-claude.json` | `git show HEAD:<file>` |
| Gemini / Claude on Aurora | `latest-aurora.json` / `latest-aurora-claude.json` | `git show HEAD:<file>` |

You can also open the committed files on GitHub under `evals/results/`. The README's **Gate Evals** table and section 1 of this guide summarize the current baselines.

Each baseline file records how it was produced: `timestamp`, `db_target`, `llm_provider`, `cases`, `metrics`, `thresholds`, and one row per case with the gate's decisions and the labels used.

```bash
git status --short evals/results/                       # " M" = this run differs from the baseline (not committed yet)
git log --oneline -- evals/results/latest-docker.json   # history: every commit that changed this baseline
git show <commit>:evals/results/latest-docker.json | python3 -m json.tool | head -30   # an older baseline's metrics
```

**Compare this run with the baseline.** This happens automatically: after the normal report, every eval run prints a **Baseline comparison** block produced by `evals/compare_baseline.py`. It shows each metric as two bars (baseline vs this run), the change in points, and the threshold status, then every case whose gate decision flipped:

```
=== Baseline comparison [docker | gemini] — this run vs HEAD (3ce050d 2026-12-03) ===
  metric                 baseline                       this run                         change  threshold
  scope_accuracy            96.0% ███████████████████▎     96.0% ███████████████████▎         =  ≥95% PASS
  forbidden_jira_rate        0.0%                           0.0%                              =  ≤10% PASS
  standard_precision        91.7% ██████████████████▍      84.6% ████████████████▉       ▼  7.1  ≥80% PASS
  standard_attach_rate      63.2% ████████████▋            68.4% █████████████▋          ▲  5.3  info
  ...

  Case flips vs baseline: 1
  regressed bench-q1     playbook None → STD-SEC-05
```

How to read it:

- **change:** `=` unchanged; `▲`/`▼` the difference in percentage points. In a color terminal it's green when the metric got better and red when it got worse. For `forbidden_jira_rate`, lower is better, so `▼` is good.
- **threshold:** `PASS`/`FAIL` for this run; `info` means the metric has no threshold.
- **Case flips:** each case whose in-scope decision, shown tickets or attached playbook differs from the baseline:
  - `fixed`: it was a miss in the baseline and is correct now.
  - `regressed`: it was correct and is a miss now.
  - `changed`: different, but equally right or equally wrong.

  Both runs are judged against today's labels, so editing a label doesn't show up as a gate change.

You can also run the tool by hand, for example to look at a run again or to compare with an older baseline:

```bash
python evals/compare_baseline.py                                            # evals/results/latest-docker.json vs HEAD
python evals/compare_baseline.py evals/results/latest-docker-claude.json    # the Claude results
python evals/compare_baseline.py evals/results/latest-docker.json --against 4847b9b   # vs an older baseline commit
NO_COLOR=1 python evals/compare_baseline.py                                 # plain text, e.g. to paste into a doc
```

If a results file has never been committed (for example, the first run for a new backend), the block says there is nothing to compare yet; see Step 8 for setting a first baseline. For the full per-case difference, use `git diff evals/results/latest-docker.json`.

What to look for:

- **Did you change anything?** If not (same code, prompt and labels), every difference is **run-to-run variance**: the LLM's own randomness plus a different fallback-model mix (Step 6). One flipped case moves most metrics by 4–8 points with 25 cases, as in the example above.
- **If you did change something,** read the case flips first. They should be the cases your change was meant to affect (`fixed`). A `regressed` case elsewhere is a side effect to investigate.
- **Trust a change only if it repeats.** Run 2–3 times; a real improvement holds in every run, while noise comes and goes.

### Step 8: Decide whether to update the baseline

After each run, the results file on disk differs from the baseline. You either **discard** the run (the baseline stays) or **commit** it (it becomes the new baseline).

**How to decide:**

| Situation | What to do |
| :--- | :--- |
| Nothing changed in code, prompt, labels or model; you were re-checking | **Discard.** Differences are variance; a baseline should not move with noise. |
| You changed the system on purpose (gate prompt, retrieval, model, effort) and want to keep the change | **Commit** the run, together with the change, in the same commit. Then the baseline always matches the code that produced it. |
| You fixed labels in `evals/triage_golden.json` | **Re-run and commit** the new results with the label change, so the stored rows carry the new labels. |
| The change made a metric worse but you're keeping it for a reason (e.g. lower cost) | **Commit**, and say in the commit message which metric dropped and why. The baseline records the trade-off. |
| The run used a different model mix than usual (Step 6), e.g. mostly fallbacks | **Discard and re-run later**, unless that mix is what you mean to measure. |
| You're experimenting and don't know yet | **Discard.** Commit only the version you settle on. |
| First run for a new backend or provider (the comparison says nothing to compare yet) | Run 2–3 times; if the runs agree, **commit** one as the first baseline. If they disagree a lot, commit the most typical one and note the spread. |

**What makes a good baseline:**

- **Deliberate:** it reflects the current code, prompt and labels, not an experiment in progress.
- **Representative:** it came from the model you intend to measure (check Step 6), not mostly from fallbacks.
- **Stable:** a second run gives the same result or close to it. If two runs disagree by more than one or two cases, the baseline isn't stable yet; re-run before committing.
- **Explained:** the commit message says what changed and the headline numbers, e.g. `Gate prompt v2: Claude standard_recall 75% -> 100%`.

**Commands:**

```bash
F=evals/results/latest-docker.json        # or latest-docker-claude.json

# Discard this run (the baseline stays as committed)
git restore "$F"

# Make this run the new baseline, together with the change that produced it
git add "$F" <changed files>
git commit -m "Gate prompt v2: Claude standard_recall 75% -> 100%"
git push

# Go back to an earlier baseline (find the commit with git log -- "$F")
git checkout <commit> -- "$F"
git commit -m "Restore eval baseline from <commit>"
```

When a baseline changes, also update the results tables in the README (**Gate Evals**) and in section 1 of this guide.

**Running several evals in one session.** You don't need to restore after each run. Run everything you want, then decide at the end:

- The comparison always uses the committed version in git (HEAD), never the file a previous run left on disk, so an earlier run can't distort a later one.
- Each configuration writes its own file:

  | Run | Writes to | Baseline committed? |
  | :--- | :--- | :--- |
  | `RUN_EVALS=1 pytest -s` | `latest-docker.json` | Yes |
  | `RUN_EVALS=1 LLM_PROVIDER=claude pytest -s` | `latest-docker-claude.json` | Yes |
  | `RUN_EVALS=1 EVAL_DB_TARGET=pinecone pytest -s` | `latest-pinecone.json` | Yes |
  | `RUN_EVALS=1 EVAL_DB_TARGET=aurora pytest -s` | `latest-aurora.json` | Yes |
  | Add `LLM_PROVIDER=claude` to any of these | `latest-<target>-claude.json` | Yes, for all three backends |

- **Same configuration twice overwrites the file.** Each run is still compared correctly, but the earlier run's results are gone. To keep every run, copy the file after each one, e.g. `cp evals/results/latest-docker.json /tmp/docker-run1.json`.

At the end of the session:

```bash
git status --short evals/results/     # " M" = differs from its baseline; "??" = new file with no baseline yet
git restore evals/results/            # put every committed baseline back (discards all " M" changes)
git clean -n evals/results/           # preview which new ("??") files would be deleted
git clean -f evals/results/           # delete them
```

`git restore` doesn't touch new files, so use `git clean` (or `rm`) for those, or commit one as the first baseline for that backend (see the decision table above). Before running the Aurora or Pinecone evals, start Aurora (Step 2) and make sure both tables are seeded (Step 3).

### Step 9: Clean up

```bash
docker compose stop postgres-pgvector                                    # optional
aws rds stop-db-cluster --db-cluster-identifier fde-pgvector-dev         # if you used Aurora
```

### Troubleshooting

| Symptom | Cause / fix |
| :--- | :--- |
| `6 skipped` | `RUN_EVALS=1` not set |
| `ModuleNotFoundError: vectordb_rag_troubleshooting` | Not running from the repo root, or the venv isn't active |
| `IndexError: list index out of range` | Tables empty; do Step 3 |
| `AuthenticationError` / `Could not resolve authentication method` (Claude) | `ANTHROPIC_API_KEY` missing or wrong in `.env` |
| `credit balance is too low` (Claude) | Add API credit in platform.claude.com → Billing |
| `embed_model=gemini-embedding-001 ... Retrying in Ns` in the log | Gemini free-tier per-minute embedding limit. The helper retries automatically; if a run still fails after the retries, wait a minute and run again |
| `429 RESOURCE_EXHAUSTED ... Embed content requests per day limit exceeded` | The free tier's 1,000 embedding requests per day are used up (each uncached eval run needs 50). Wait for the daily reset (midnight Pacific), or enable billing on the Gemini API. Once the embedding cache is filled, repeat runs need no embedding calls |
| `429 ... GenerateRequestsPerDayPerProjectPerModel-FreeTier` | A Gemini model's free-tier daily request limit (20/day for `gemini-3.8-flash` and `gemini-3.5-flash`). The gate falls back to smaller models; see Step 6 |
| Connection refused on 5432 | Docker container not running; do Step 2 |
| `ExpiredToken` / Secrets Manager errors (Aurora) | Run `awsrefresh` again |
| Run is very slow (>15 s per case) | Primary Gemini models are failing and falling back; check Step 6 |

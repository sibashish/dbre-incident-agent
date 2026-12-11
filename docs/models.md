# Models used and planned

Last updated 2026-12-10. One list of every model this project uses or plans to try, with what it is for. Parameter counts are rounded from the model cards; memory is for 4-bit weights (Ollama) or the default precision (Hugging Face). Check the model card before relying on an exact number.

## Hosted (API)

| Model | Used for | Status |
|---|---|---|
| `gemini-3.5-flash-lite` (`GEMINI_MODEL`) | gate, guidance, follow-ups (Gemini provider) | in use |
| `gemini-embedding-001`, 768 dimensions | all embeddings (never mix with another embedding model in one store) | in use |
| Claude Haiku 5.5 (`claude-haiku-5-5`), Sonnet 5.5 fallback | gate, guidance, follow-ups (Claude provider); `fast` tier | in use |
| a vision-capable `fast`-tier model (Claude Haiku or Gemini Flash) | screenshot → structured symptom (design section 12b) | planned |

## Local (open-weight)

| Role | Full name | Ollama tag / Hugging Face id | Parameters | Memory (approx.) | Status |
|---|---|---|---|---|---|
| Cross-encoder reranker | BGE Reranker v2 M3 | `BAAI/bge-reranker-v2-m3` (sentence-transformers, pinned revision) | ~0.57 B | 1–2 GB | in use (on by default) |
| Context lines for chunks (contextual retrieval), LLM reranker comparison | Qwen3-8B | `qwen3:8b` (`Qwen/Qwen3-8B`) | ~8.2 B | ~5 GB | planned |
| Comparison LLM (optional) | Llama 3.1 8B Instruct | `llama3.1:8b` (`meta-llama/Llama-3.1-8B-Instruct`) | ~8.0 B | ~5 GB | optional |
| Comparison LLM (optional) | Mistral 7B Instruct v0.3 | `mistral:7b` (`mistralai/Mistral-7B-Instruct-v0.3`) | ~7.2 B | ~4 GB | optional |
| Local embeddings (option 1) | BGE-M3 | `BAAI/bge-m3` | ~0.57 B | 1–2 GB | candidate |
| Local embeddings (option 2) | Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B` | ~0.6 B | 1–2 GB | candidate |
| Groundedness checker | HHEM-2.1-Open | `vectara/hallucination_evaluation_model` (Flan-T5-base) | ~0.25 B (estimate) | < 1 GB | candidate (open decision 3) |
| Groundedness checker | MiniCheck-Flan-T5-Large | `lytang/MiniCheck-Flan-T5-Large` | ~0.78 B | ~3 GB | candidate |
| Groundedness checker (larger) | Bespoke-MiniCheck-7B | `bespokelabs/Bespoke-MiniCheck-7B` (Ollama `bespoke-minicheck`) | ~7–8 B | ~5 GB | candidate |

## Hardware notes

- Rule of thumb: about 0.6 GB of memory per billion parameters at 4 bits, plus working space. Memory decides what fits; memory bandwidth decides generation speed.
- Development machine: Apple M4, 24 GB: runs every local model here, one or two at a time.
- Ollama is not installed yet: `brew install ollama && brew services start ollama && ollama pull qwen3:8b`. Turn Qwen3's thinking off for context lines and reranking (`"think": false`), or calls take several times longer.

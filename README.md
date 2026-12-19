# docs-copilot

[![CI](https://github.com/daniel111s/docs-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/daniel111s/docs-copilot/actions/workflows/ci.yml)

Ask a question about Spring Boot and get an answer built only from the official reference docs, with every claim cited. An eval suite measures how often those answers are right, and CI blocks changes that make them worse.

- Reranking lifts correctness from 0.75 to 0.87 and puts every expected source in the top 5.
- The LLM judge agrees with hand-reviewed labels at Cohen's kappa 0.78 (the first rubric managed 0.14).
- CI blocked a prompt that answered from general knowledge, although its correctness did not drop.

**Try it:** [interactive API on Cloud Run](https://docs-copilot-196505111466.europe-west3.run.app/docs), or:

```bash
curl -s -X POST https://docs-copilot-196505111466.europe-west3.run.app/ask \
  -H 'content-type: application/json' \
  -d '{"question": "How do I change the server port?"}'
```

```json
{
  "answer": "You can change the server port by configuring the `server.port` environment property [3]. ... For servlet web applications, you can programmatically configure the port by ... implementing `WebServerFactoryCustomizer` ... [5]",
  "answered": true,
  "citations": [
    {"number": 5, "chunk_id": 1013,
     "heading_path": ["Servlet Web Applications", "Embedded Servlet Container Support", "Customizing Embedded Servlet Containers"],
     "url": "https://docs.spring.io/spring-boot/3.5/reference/web/servlet.html"},
    "..."
  ],
  "retrieval_ms": 215,
  "llm": {"model": "google/gemini-3.5-flash-lite", "input_tokens": 2919, "output_tokens": 577, "cost_usd": 0.0023, "latency_ms": 1799}
}
```

Shortened. If the docs do not answer the question, the service says so instead of guessing.

## Results

68 questions (golden set v2: 57 answerable, 11 that the docs do not answer). 53 were written by another model without looking at the docs, so they use a user's words rather than the docs' words. All of them were then reviewed and corrected by hand, case by case, and frozen.

| Retrieval variant | recall@5 | MRR | faithfulness | correctness |
|---|---|---|---|---|
| `vector` | 0.947 | 0.786 | 1.000 | 0.745 |
| `hybrid`: vector + full-text, RRF | 0.895 | 0.753 | 0.978 | 0.714 |
| `hybrid_rerank`: hybrid top 50, reranked | 1.000 | 0.909 | 0.980 | 0.873 |
| `vector_rerank` (deployed): vector top 50, reranked | 1.000 | 0.909 | 0.942 | 0.875 |

- **recall@5**: the expected source is among the 5 chunks the model gets. **MRR**: how high it is ranked.
- **faithfulness**: every claim in an answer is backed by the chunks it cites (answered questions only). **correctness**: the answer gives the core facts of the reference answer.
- Full-text search made ranking worse here, not better ([why](docs/failure-modes.md#5-hybrid-retrieval-with-plain-rrf-ranked-worse-than-vector-alone-dc-10)).
- `vector_rerank` is deployed because a paired comparison with `vector` on the same questions, decided by a rule fixed before it was run, shows it gives more correct answers: correctness +0.13, 95% CI [+0.02, +0.24]. Six of the nine gains are questions `vector` answered with "not found" because the right chunk was ranked too low. The price: faithfulness fell from 1.000 to 0.957 on the paired questions (CI [-0.11, 0.00], two answers added a detail from outside the sources) and each question makes one more API call ([details](docs/decisions.md#vector_rerank-deployed-after-a-paired-comparison-with-vector-dc-27)).
- Every variant refused all 11 questions that the docs do not answer.

Tables are generated from the committed reports by `uv run python -m evals.readme_tables`.

## The eval gate in action

The gate fails a pull request when recall@5 < 0.92, MRR < 0.75, faithfulness < 0.93, correctness < 0.68 or refusal < 1.0 ([thresholds](evals/thresholds.yaml)), and lists every question that got worse than on `main`.

To test it, a pull request changed the prompt to answer from general knowledge, cite nothing and never refuse. [CI blocked it](https://github.com/daniel111s/docs-copilot/actions/runs/47783252918): faithfulness 0.353, refusal 0.364, 35 questions worse.

Correctness stayed at 0.745, the same as on `main`: answers from general knowledge are often right. A gate on correctness alone would have merged that prompt. Faithfulness and refusal catch an answer that does not come from the docs.

## Can the judge be trusted?

Answers are graded by an LLM judge, so the judge was graded first. 50 answers were labelled pass or fail: a model drafted the labels without seeing the judge's verdicts, and I reviewed every one and kept all 100 verdicts as drafted. Each candidate judge then graded the same 50 answers. Agreement is Cohen's kappa (1 is perfect, 0 is chance) with a 95% bootstrap interval:

| Judge setup | correctness kappa |
|---|---|
| Claude Haiku 5.5, rubric v1 | 0.14 [0.05, 0.28] |
| Claude Haiku 5.5, rubric v2 | 0.60 [0.29, 0.86] |
| **Qwen4 35B A3B, rubric v2 (in use)** | **0.78 [0.38, 1.00]** |

The first rubric failed good answers for missing minor details; splitting the reference facts into core and supporting fixed most of it. Qwen was chosen from five judges ([all results](docs/decisions.md#judge-model-chosen-by-calibration-qwen4-35b-a3b-dc-18)) by a rule written before the runs, and costs about a third of Haiku. With 50 answers and one reviewer the intervals are wide: this shows the judge is usable, not that Qwen is clearly better than Haiku with rubric v2. Faithfulness kappa says little here, because the labels pass 47 of 50 answers and leave almost no failures to agree on.

## Cost and latency

Cloud Run with 1 vCPU and 512 MiB, scaling to zero. Golden v2 questions sent one after another to the public URL:

| Variant | Requests | p50 | p95 | cold start | answer model cost |
|---|---|---|---|---|---|
| vector | 67 | 888 ms | 1388 ms | about 6 s | about $0.001 per question |
| vector_rerank (deployed) | 9 | 1344 ms | 1838 ms | - | about $0.001 per question |

p50 and p95 are over requests on a running instance. The reranker adds one call to Voyage: on the same 9 questions the median retrieval time went from 203 ms to 590 ms and the median total from 904 ms to 1344 ms. With 9 requests the rerank p95 is close to the slowest one, a rough figure. The rerank call itself costs about $0.0015 per question on top of the answer model. The cold start is the first request after the service scaled to zero: about 6 s (three starts, 5.4-5.9 s from instance start to app ready), about 3 s of it Python imports and 1 s app startup. Before the API stopped importing an unused SDK, three starts took 6.9-18.1 s; that is too few to credit the change with all of the difference ([details](docs/decisions.md#cold-start-the-anthropic-sdk-left-out-of-the-api-startup-timed-in-the-log-dc-26)). Long answers cost more, like the $0.0023 example above.

## How it works

How an answer is made:

```mermaid
flowchart TB
    subgraph offline["Ingest, once per docs version"]
        H["Spring Boot 3.5 HTML<br/>83 pages, SHA-256 pinned"] --> CH["Heading-aware chunks<br/>400-800 tokens"]
        CH --> EM["Embed<br/>Voyage voyage-4-lite"]
    end
    EM --> DB[("Postgres on Neon<br/>pgvector + tsvector<br/>518 chunks")]

    subgraph online["POST /ask on Cloud Run"]
        Q[Question] --> QE[Embed question]
        QE --> V[Vector search]
        V -. hybrid .-> F["+ full-text, RRF"]
        V -. rerank .-> RR["Voyage rerank-3<br/>top 50 to top 5"]
        F -.-> RR
        V --> P["Prompt with chunks [1]..[5]"]
        RR --> P
        P --> LLM["Gemini 3.5 Flash-Lite<br/>via OpenRouter"]
        LLM --> CC{"Every [n] cites a<br/>chunk it was given?"}
        CC --> A[Answer + sources]
    end
    DB --> V
    online -. one trace per question .-> LF[Langfuse]
```

How quality is kept:

```mermaid
flowchart LR
    PR[Pull request] --> CI[CI: fresh ingest]
    CI --> RE["Retrieval evals<br/>recall@5, MRR"]
    CI --> AE["Answer evals<br/>68 golden questions"]
    AE --> J["LLM judge<br/>calibrated on hand-reviewed labels"]
    RE --> G{"Thresholds +<br/>worse questions"}
    J --> G
    G -- fail --> B[Blocked]
    G -- pass --> M[Merge] --> D[Deploy to Cloud Run]
```

- **Ingestion**: the pinned HTML of the reference docs, cut along headings with code blocks and tables never split, embedded once and cached by text hash.
- **Retrieval**: four variants chosen by one setting, so the evals compare them on the same data.
- **Generation**: prompts are versioned files. A citation of a chunk the model was not given is a bug and fails a test.
- **Observability**: every question is one Langfuse trace (OpenTelemetry) with retrieval and generation spans, tokens and cost. JSON logs carry the same trace id.
- **Deploy**: a push to `main` builds the image and deploys it through Workload Identity Federation, with no stored cloud keys. The service reads Postgres through a read-only role.

More: [architecture](docs/architecture.md), [decisions with their alternatives](docs/decisions.md), [deploy](docs/deploy.md).

## What went wrong

Each failure is written up in [docs/failure-modes.md](docs/failure-modes.md) with how it was found, the cause and what now guards against it. Some of them:

- Most chunks did not start with their section heading, and some sections lost theirs entirely, so they could never be retrieved. A review of the golden set found it, not a test.
- Adding full-text search with standard RRF fusion made ranking worse on both question sets.
- The first judge rubric failed half of the answers that the labels pass (kappa 0.14).
- The broken-prompt demo first failed for the wrong reason: the judge returned an empty reply, which crashed the evals before the gate could report.

## Limitations

- One run per variant and one reviewer for the labels, so small differences are within noise.
- The calibration labels are a model's drafts that I reviewed without changing any. Reviewing a draft can anchor on it, so the judge's kappa may partly measure agreement with that model; labelling a sample blind, without the drafts, would check it.
- Spring Boot 3.5 reference docs only, English only, single-turn questions.
- The public endpoint has no authentication. Spend is capped by one instance, a 1000-character question limit and a credit limit on the model API key.
- A cold start of about 6 s is the price of scaling to zero.

## Run it locally

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker. Put Voyage AI and OpenRouter keys into `.env` (see `.env.example`); Langfuse is optional.

```bash
uv sync
docker compose up -d                                         # Postgres with pgvector
uv run python -m docs_copilot.ingest.download                # pinned docs, about 1.5 min, free
uv run python -m docs_copilot.ingest --source data/raw       # chunk and embed, about $0.004
uv run python -m docs_copilot.ask "How do I change the server port?"
uv run uvicorn docs_copilot.api.main:app --reload            # the API on localhost:8000
uv run pytest                                                # unit tests, no network
```

Answer evals cost about $0.09 per variant: `uv run python -m evals.run_answer_evals --variant vector`.

Built with Python 3.12, FastAPI, Postgres (pgvector, tsvector), Voyage AI, OpenRouter, OpenTelemetry with Langfuse, GitHub Actions, Cloud Run and Neon. [MIT license](LICENSE).

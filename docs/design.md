# Design: Industrial Knowledge Assistant

An assistant for industrial engineers that answers questions from **two kinds of sources at once**:
- technical documents: standards, handbooks and procedures;
- **machine data**: sensor readings and failures.

Every answer cites the page, or the query, behind it. When the evidence is too thin, it says "not enough evidence" instead of guessing.

## Example questions

- **Documents.** "What does NIST SP 800-82 recommend for remote access to an OT network?"
  It answers with page and section citations.
- **Machine data.** "Which failure type is most common on type-L machines, and at what tool wear?"
  It answers with the SQL it ran.
- **Both.** "Machines with high torque fail more often. What do the handbooks say causes that?"
  It answers with the data result and document citations.

## Principles

1. **Structure is kept.** Technical PDFs are parsed with their pages, numbered sections and tables. A citation points to a page and a section, not just to a file.
2. **Two kinds of evidence.** An agent sends each question to document retrieval, to a read-only SQL tool over the sensor data, or to both.
3. **Measured, not claimed.** A golden question set scores:
   - retrieval recall@k;
   - citation accuracy;
   - faithfulness;
   - SQL correctness.

   CI fails when a change makes retrieval or the machine data worse. The scores that need a
   real model (citations, faithfulness) are run by hand, because they cost money.
4. **No framework at the core.** Chunking, retrieval and the agent loop are written directly, so every step can be tested on its own.
5. **Swappable providers.** The LLM sits behind one interface. A fake provider runs in tests and CI, so they never call a paid API. Embeddings come from an open model.

## Stack

- Python 3.12 and FastAPI.
- Qdrant for vectors, and BM25 for keywords.
- SQLite for the machine data, with Postgres later.
- React for the web page; Docker and a Qdrant server to run it.
- sentence-transformers for embeddings.
- Anthropic Claude as the default LLM.

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `contracts` | Shared types and the `Protocol` of each module. They grow feature by feature: a type exists only once a feature uses it. | none |
| `ingestion` | Finds files, downloads the corpus from a manifest with licenses and hashes, loads PDF/DOCX/TXT with pages, sections and tables. | `contracts` |
| `indexing` | Section-aware chunking, embeddings, a vector index and a BM25 index, rebuilt incrementally. | `ingestion` |
| `retrieval` | Hybrid search (BM25 + vectors), reranking, and filters by document and section. | `indexing` |
| `machine-data` | Loads the sensor CSV into SQL with a typed schema. Read-only SQL tool: it refuses writes and enforces row limits and timeouts. | `contracts` |
| `agent` | Routes the question, calls the tools, writes a cited answer, and refuses when the evidence is too thin. | `retrieval`, `machine-data` |
| `evals` | The golden set, the scores and the CI gate. | `agent` |
| `api-ui` | FastAPI endpoints, and a web UI that shows the answer, its citations and the SQL that ran. | `agent` |
| `ops` | Docker, CI, and a trace for each answer (latency, tokens, cost, tools used). A live demo is not part of 1.0.0. | `api-ui` |

```
contracts ─┬─> ingestion ─> indexing ─> retrieval ─┐
           └─> machine-data ───────────────────────┴─> agent ─┬─> evals
                                                              └─> api-ui ─> ops
```

## Roadmap

Each feature is one pull request with its own tests.

| # | Feature | Visible result |
|---|---|---|
| F1 | Find the documents | `ieka discover data/raw` lists the readable files, sorted |
| F2 | Fetch the corpus from a manifest (URL, license, SHA-256) | `ieka fetch` downloads and verifies every source |
| F3 | Read PDF pages | `ieka show <file> --page 12` |
| F4 | Detect sections | `ieka sections <file>` prints the outline |
| F5 | Section-aware chunks | `ieka chunks <file> --stats` |
| F6 | Machine data in SQLite, behind a read-only SQL tool | `ieka sql "SELECT ..."`; writes are refused |
| F7 | BM25 keyword search | `ieka search "remote access"` shows the top chunks, with page and section |
| F8 | Embeddings, a vector index and hybrid search | `ieka embed`, then `ieka search "remote access" --mode hybrid` fuses keywords and meaning |
| F9 | The agent: routing, cited answers, refusal | `ieka ask "..."` prints an answer with its sources, or says "not enough evidence" |
| F10 | Golden questions and a CI gate | `ieka eval retrieval --gate` fails when a score falls |
| F11 | The HTTP API | `ieka serve`, then `POST /api/ask` |
| F12 | The web page | the answer, its pages and the SQL that ran |
| F13 | Docker | `docker compose up --build` starts the assistant and Qdrant |
| F14 | Traces and version 1.0.0 | `ieka stats` totals time, tokens and cost |

## Corpus

Only documents that allow redistribution or are in the public domain:

- NIST SP 800-82r3 (Guide to OT Security).
- The DOE Fundamentals Handbooks: Mechanical Science, and Instrumentation and Control.
- The AI4I 2020 Predictive Maintenance Dataset (UCI).

The license of each source is recorded in the manifest. Raw files are downloaded by `ieka fetch` and are never committed.

## Out of scope for V1

- Diagrams and images inside PDFs (OCR or vision models).
- Real-time sensor streams.
- User accounts and per-user access.
- Fine-tuning. Measure first, and tune only where the evals show a gap.

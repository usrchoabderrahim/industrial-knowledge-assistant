# Industrial Knowledge Assistant

Ask questions about industrial documents **and** machine data, and get answers that cite their evidence.

- **Documents**: standards, handbooks and procedures, such as NIST SP 800-82 and the DOE Fundamentals Handbooks. Each answer cites the page and the section.
- **Machine data**: sensor readings and failures, from the AI4I 2020 dataset. Each answer shows the SQL it ran.
- When the evidence is too thin, it says so instead of guessing.

## Example questions

- *"What does NIST SP 800-82 recommend for remote access to an OT network?"* is answered from the documents, with page and section citations.
- *"Which failure type is most common on type-L machines, and at what tool wear?"* is answered from the sensor data, with the SQL that was run.
- *"Machines with high torque fail more often. What do the handbooks say causes that?"* is answered from both, with the data result and the document citations.

## Run it with Docker

```
docker compose up --build       # then open http://localhost:8000
```

The first start downloads the corpus and the embedding model and gives every chunk a vector, which takes a few minutes; later starts reuse them. It runs two containers: the assistant and a Qdrant server. For answers, set `ANTHROPIC_API_KEY` in your shell or in a `.env` file; without it, search still works. `IEKA_RETRIEVAL=bm25` skips the vectors. The port is published on this machine only.

## Quick start

Requires Python 3.12 or newer.

```
python -m venv .venv
.venv/Scripts/activate          # Linux and macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Download the corpus (about 19 MB) from the sources in [data/manifest.toml](data/manifest.toml):

```
$ ieka fetch
NIST.SP.800-82r3.pdf       downloaded     8.6 MB
...
ai4i2020.zip               downloaded   522.2 KB
6 sources: 6 downloaded, 0 up to date, 0 failed
```

Every file is checked against the SHA-256 in the manifest, and it only gets its final name once it is complete and verified. Running the command again downloads nothing. A failed source is reported on stderr, the others are still fetched, and the exit code is 1. Run it from the repository root, or pass `--manifest` and `--dest`.

List the documents the assistant can read (PDF, TXT and DOCX by default, recursively, hidden files skipped):

```
$ ieka discover data/raw
DOE-HDBK-1013-92-VOL1.pdf     1.4 MB
...
NIST.SP.800-82r3.pdf          8.6 MB
5 files

$ ieka discover data/raw --ext txt --ext docx
```

A missing folder is an error with exit code 1, and the message goes to stderr.

Print the text of one page of a PDF:

```
$ ieka show data/raw/NIST.SP.800-82r3.pdf --page 30
NIST.SP.800-82r3.pdf, page 30 of 316

NIST SP 800-82r3  Guide to Operational Technology (OT) Security
September 2023
13
Figure 2 shows the components and general configuration of a SCADA system. ...
```

Pages are counted from 1 in file order, the way a PDF viewer counts them, and every citation uses that number. It is not the number printed on the page: page 30 above is printed "13".

Print the outline of a PDF, with the page where each section starts:

```
$ ieka sections data/raw/NIST.SP.800-82r3.pdf
p.  18  Executive Summary
p.  23  1. Introduction
p.  23    1.1. Purpose and Scope
...
277 sections, from the PDF outline

$ ieka sections data/raw/DOE-HDBK-1018-93-VOL1.pdf
...
p.  95  CENTRIFUGAL PUMPS
p. 105  CENTRIFUGAL PUMP OPERATION
p. 112  POSITIVE DISPLACEMENT PUMPS
18 sections, from headings detected in the text
```

The PDF's own outline (its bookmarks) is used when it has one. Otherwise headings are detected in the text: numbered headings ("2.3.1. SCADA Systems") or headings in capitals, after removing running headers, footers and tables of contents. On NIST SP 800-82r3, scored against its outline, the detector finds 82% of the headings with 99% precision (`python scripts/evaluate_sections.py data/raw/NIST.SP.800-82r3.pdf`).

Cut a PDF into chunks, the passages that search will retrieve and answers will cite:

```
$ ieka chunks data/raw/NIST.SP.800-82r3.pdf --stats
708 chunks in 277 sections
words per chunk: min 12, median 180, max 200
chunks over two or more pages: 332
```

A chunk never spans two sections, keeps the first and last page it comes from, and leaves out running headers, footers and tables of contents. Chunks are up to 200 words, end at a sentence when they can, and repeat 40 words of the previous chunk (`--max-words`, `--overlap`). A chunk's id is a hash of its document, section and text, so it stays the same from one run to the next. Without `--stats`, every chunk is listed with its id, pages and first words.

Cut every PDF of a folder into chunks once, then search them by keywords:

```
$ ieka index
1407 chunks from 5 documents written to data\index\chunks.jsonl

$ ieka search "centrifugal pump cavitation" -k 2
 1  20.72  DOE-HDBK-1018-93-VOL1.pdf  p. 106  CENTRIFUGAL PUMP OPERATION
    is called cavitation. Cavitation in a centrifugal pump has a significant effect on pump performance. Cavita...
 2  20.40  DOE-HDBK-1018-93-VOL1.pdf  p. 105  CENTRIFUGAL PUMP OPERATION
    CENTRIFUGAL PUMP OPERATION Improper operation of centrifugal pumps can result in damage to the pump and los...
2 results
```

`ieka index` takes about 35 seconds on the whole corpus and writes one JSON line per chunk to `data/index/chunks.jsonl` (gitignored, rebuilt from the corpus). `ieka search` ranks the chunks with BM25, written out in [retrieval/bm25.py](src/ieka/retrieval/bm25.py): a rare word counts for more than a common one, a repeated word helps with diminishing returns, and a long chunk is discounted. The section title is searched too. It reads the index and builds the ranking in memory (0.3 s for 1,407 chunks), and a query then takes under a millisecond. Keywords only: "remote access" does not find a passage that says "connecting from outside the plant", which is what vector search will add.

Search by meaning as well, and fuse the two rankings:

```
$ pip install -e ".[embed]"      # the real model: sentence-transformers, about 200 MB
$ ieka embed                     # BGE small, the default embedder
$ ieka search "remote access" --mode hybrid -k 3
```

`ieka embed` gives every chunk a vector with [BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions, 512-token window, MIT license) and stores it in Qdrant, in `data/index/qdrant`. It only embeds the chunks the store does not hold yet: a chunk id is a hash of its text, so an unchanged chunk keeps its vector, and running the command again embeds nothing:

```
$ ieka embed --embedder hash
1407 chunks: 1407 embedded, 0 kept, 0 removed (hash-256, 256 dimensions)
$ ieka embed --embedder hash
1407 chunks: 0 embedded, 1407 kept, 0 removed (hash-256, 256 dimensions)
```

Qdrant runs as a library here, so there is no server to start. In that mode it saves every point to SQLite one by one, which makes the first `ieka embed` slow on a disk that is slow to sync (4 minutes for 1,407 chunks on the author's machine). A Qdrant server does not have that cost: pass its URL with `--store http://host:6333`, as the Docker setup does.

`--mode` is `bm25` (the default), `vector` or `hybrid`. Hybrid runs both searches and merges their rankings with Reciprocal Rank Fusion: a chunk scores `1 / (60 + rank)` in each list it appears in, and the scores add up. Only ranks are used, because a BM25 score (about 10) and a cosine similarity (about 0.8) cannot be compared. `--embedder hash` swaps the model for a stand-in that has no notion of meaning: it exists for tests and for trying the commands without the download. The scores of each mode are under [Measured](#measured).

Ask a question. The agent decides whether to search the documents, query the machine data, or both, and answers with its evidence:

```
$ pip install -e ".[llm]"            # the Anthropic SDK
$ ieka ask "Which machine type fails most, and what do the documents say about remote access?"
Failures: H 21 of 1003, L 235 of 6000, M 83 of 2997. Remote access is covered in section 6.2.10.

Sources
[S1] SQL: SELECT type, COUNT(*) AS machines, SUM(machine_failure) AS failures FROM readings GROUP BY type ORDER BY type
     type | machines | failures
     H | 1003 | 21
     L | 6000 | 235
     M | 2997 | 83
[D1] NIST.SP.800-82r3.pdf, p. 139-140, 6.2.10. Remote Access
```

The output above comes from the real index and database with a scripted model, not a live one (see the pull request for F9). Each step is a few lines you can read in [agent/agent.py](src/ieka/agent/agent.py):

1. **Route.** One model call, which sees only the question and the table schema, decides: documents, a SQL query, or both.
2. **Fetch.** The documents are searched (`--retrieval bm25|vector|hybrid`, top `-k 5`), and the SQL runs through the read-only tool of F6.
3. **Refuse.** With no evidence at all, the model is not even asked.
4. **Answer.** A second call writes the answer from the evidence, wrapped in tags the model is told to treat as data, and names the labels it used.
5. **Ground.** Code checks the reply. A label that is not in the evidence is dropped, and an answer left with no valid label becomes "Not enough evidence" with the reason.

So a sentence hidden in a document cannot reach the router, cannot make the SQL tool write, and cannot invent a source. The default model is `claude-opus-5-5` (`--model`), reached with your Anthropic credentials (`ant auth login`, or `ANTHROPIC_API_KEY`). The model sits behind a one-method interface, and the tests drive the agent with a scripted one, so they never call the API.

Load the machine data into SQLite, then query it:

```
$ ieka load-machines
10000 readings loaded into data/machines.db

$ ieka sql "SELECT type, COUNT(*) AS machines, SUM(machine_failure) AS failures FROM readings GROUP BY type"
type  machines  failures
----  --------  --------
H     1003      21
L     6000      235
M     2997      83
3 rows

$ ieka sql "DROP TABLE readings"
ieka: refused: not authorized
```

The table `readings` has one row per reading of the AI4I 2020 dataset, with typed columns named after their units (`torque_nm`, `tool_wear_min`) and the five failure modes spelled out (`tool_wear_failure`, `heat_dissipation_failure`, `power_failure`, `overstrain_failure`, `random_failure`). `ieka sql` only reads, and four separate safeguards enforce it: the file is opened read-only, the connection is set to `query_only`, an authorizer allows nothing but reading tables and calling functions, and a call runs a single statement. At most 200 rows are returned (`--max-rows`), and a query is stopped after 2 seconds.

Serve it over HTTP:

```
pip install -e ".[api,llm]"
ieka serve                      # http://127.0.0.1:8000, search mode bm25
```

| Request | Returns |
|---|---|
| `GET /api/health` | the search mode and the model |
| `GET /api/search?q=remote+access&k=3` | passages with their document, pages and section |
| `POST /api/ask` with `{"question": "..."}` | the answer, or the reason it was refused, and the sources it cites |

Interactive documentation is at `/docs`. The index is read once at start. Searching needs no model, so it works without any credentials; `/api/ask` then answers 502, or 503 if the SDK is not installed. There are no user accounts and each question costs money, so the server listens on this machine only, answers only requests addressed to `localhost` (add others with `--allow-host`) and sends no CORS headers. Put authentication in front of it before exposing it to a network.

### The web page

A React page shows the answer, the pages it cites and the SQL that ran; a citation in the text selects its source. Build it once and `ieka serve` serves it at the root:

```
cd web
npm ci
npm run build       # needs Node 22 or newer
```

While working on it, run `ieka serve` and `npm run dev` side by side: the development server forwards `/api` to port 8000. `npm test` runs the component tests with a stubbed server.

### What each answer took

Every question asked with `ieka ask` or through the server adds one line to `data/traces.jsonl`: the question, the time of each step (route, fetch, answer), the tools used, the tokens and the cost at [list prices](src/ieka/ops/pricing.py). The answer and the passages are not stored. `ieka ask --trace` prints the line's figures with the answer, the web page shows them under it, and `ieka stats` adds them up:

```
$ ieka stats
3 questions, 1 refused
time: 2.10 s at the median, 3.40 s at p95
tokens: 6200 in, 540 out
cost: $0.0356
```

The figures above are an illustration of the format, not a measurement: the assistant has not been run against the real API yet.

## Design

- **Structure is kept.** Technical PDFs are parsed with their pages, numbered sections and tables, so a citation points to a page and a section, not just to a file.
- **Two kinds of evidence.** An agent sends each question to document retrieval, to a read-only SQL tool over the sensor data, or to both.
- **Measured, not claimed.** A golden question set scores retrieval and the machine data in CI, and can score a real model's citations, refusals and faithfulness.
- **No framework at the core.** Chunking, retrieval and the agent loop are written directly, so every step can be tested on its own.
- **Swappable providers.** The LLM sits behind one interface, and a fake provider runs in tests and CI so they never call a paid API. Embeddings come from an open model.

The architecture and the responsibility of each module are described in [docs/design.md](docs/design.md).

## Measured

[evals/golden.toml](evals/golden.toml) holds 32 document questions with the pages that answer them, 8 data questions with their SQL and rows, and 6 questions the corpus cannot answer. The document questions were written from reading the pages, not from search results. CI runs the search scores on every pull request and fails when one falls below [evals/baseline.json](evals/baseline.json).

| Search | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|
| keywords (BM25) | 0.656 | 0.906 | 0.938 | 0.767 |
| meaning (BGE small) | 0.813 | 0.906 | 0.969 | 0.854 |
| both, fused by rank | 0.688 | 0.938 | 0.969 | 0.789 |

hit@k is the share of questions with a right page in the first k passages. Read it with its limits:

- Fusion has the best hit@5, which is what the agent reads, but only by one question in 32, and it ranks the right page first much less often than meaning alone. With this golden set, "hybrid is better" is not established.
- 32 questions written by one reader make a smoke alarm, not a benchmark.
- Nothing here measures the answers. `ieka eval answers` scores citation accuracy, refusals, faithfulness and SQL correctness with a real model; it costs money and has not been run, so no figure is claimed for any of them.

```
ieka eval retrieval --mode bm25 --mode vector --mode hybrid --gate
ieka eval sql
```

## Stack

Python 3.12 and FastAPI, Qdrant for vectors and BM25 for keywords, SQLite for the machine data, and sentence-transformers for embeddings.

## Data

Only documents that allow redistribution or are in the public domain:

- NIST SP 800-82r3, Guide to Operational Technology Security.
- The DOE Fundamentals Handbooks: Mechanical Science, and Instrumentation and Control.
- The AI4I 2020 Predictive Maintenance Dataset (UCI).

The license of each source is recorded in [data/manifest.toml](data/manifest.toml). Raw files are downloaded, never committed.

## License

MIT. The documents and datasets keep their own licenses, recorded in the source manifest.

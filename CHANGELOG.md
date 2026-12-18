# Changelog

## 1.0.0

The first version that does the whole job.

- Reads PDF handbooks with their pages and sections, and cuts them into chunks that keep both.
- Searches them by keywords (BM25), by meaning (BGE small in Qdrant) or both, fused by rank.
- Answers questions from the documents, the machine data or both, through a read-only SQL tool,
  and refuses when the evidence is too thin. Code checks every citation.
- Golden questions score retrieval and the machine data, and CI fails when a score falls.
- A FastAPI server, a React page, and a Docker setup with a Qdrant server.
- A trace for every question: time per step, tools, tokens and cost.

Not verified: the answers have never been produced by the real language model. The tests use
scripted replies, so the quality of the answers, the citation accuracy and the faithfulness of a
real model are unmeasured. `ieka eval answers` measures them.

# Industrial Knowledge Assistant

Ask questions about industrial documents **and** machine data, and get answers that cite their evidence.

- **Documents**: standards, handbooks and procedures, such as NIST SP 800-82 and the DOE Fundamentals Handbooks. Each answer cites the page and the section.
- **Machine data**: sensor readings and failures, from the AI4I 2020 dataset. Each answer shows the SQL it ran.
- When the evidence is too thin, it says so instead of guessing.

## Status

Early development. The design, the modules and the roadmap are in [docs/design.md](docs/design.md).
Each feature ships as one pull request with its own tests. Only merged features are described as working.

| Feature | State |
|---|---|
| F1 · Find the documents | in progress |
| F2 · Fetch the corpus from a license manifest | planned |
| F3 · Read PDF pages | planned |
| F4 · Detect sections | planned |
| F5 · Section-aware chunks | planned |
| F6 · Machine data behind a read-only SQL tool | planned |
| F7 · BM25 keyword search | planned |

## License

MIT. The documents and datasets keep their own licenses, recorded in the source manifest.

"""Command line entry point: `ieka <command>`. The only layer that prints."""

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import median

from ieka.agent.agent import Agent
from ieka.agent.anthropic_provider import DEFAULT_MODEL, AnthropicProvider
from ieka.contracts import Answer, LlmProvider, ProviderError
from ieka.evals.answers import score_answers
from ieka.evals.gate import DEFAULT_BASELINE, compare, read_baseline, write_baseline
from ieka.evals.golden import DEFAULT_GOLDEN, load_golden
from ieka.evals.retrieval import check_data, score_retrieval
from ieka.indexing.chunks import MAX_WORDS, OVERLAP_WORDS, chunk_document
from ieka.indexing.embedders import DEFAULT_EMBEDDER, EMBEDDERS, make_embedder
from ieka.indexing.store import DEFAULT_INDEX, build_chunks, read_chunks, write_chunks
from ieka.indexing.vectors import DEFAULT_STORE, QdrantStore, sync_vectors
from ieka.ingestion.discover import discover_files
from ieka.ingestion.fetch import FetchError, fetch_source
from ieka.ingestion.manifest import load_manifest
from ieka.ingestion.pdf import read_outline, read_page, read_pages
from ieka.ingestion.sections import choose_sections, find_sections
from ieka.machine_data.load import load_ai4i
from ieka.machine_data.sql_tool import MAX_ROWS, SqlError, run_query
from ieka.ops.trace import DEFAULT_TRACES, append_trace, read_stats
from ieka.retrieval.open import MODES, open_searcher

DEFAULT_DB = Path("data/machines.db")


def human_size(size_bytes: int) -> str:
    """1536 -> "1.5 KB". Decimal units, one decimal place above bytes."""
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size_bytes} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    raise AssertionError("unreachable")


def run_discover(args: argparse.Namespace) -> int:
    root: Path = args.root
    files = discover_files(root, args.ext or None)
    names = [source.path.relative_to(root).as_posix() for source in files]
    width = max((len(name) for name in names), default=0)
    for name, source in zip(names, files, strict=True):
        print(f"{name:<{width}}  {human_size(source.size_bytes):>9}")
    print(f"{len(files)} file{'' if len(files) == 1 else 's'}")
    return 0


def run_fetch(args: argparse.Namespace) -> int:
    sources = load_manifest(args.manifest)
    width = max(len(source.filename) for source in sources)
    downloaded = failed = 0
    # One broken link must not stop the other downloads: report it and carry on.
    for source in sources:
        try:
            was_downloaded = fetch_source(source, args.dest)
        except FetchError as error:
            print(f"ieka: error: {error}", file=sys.stderr)
            failed += 1
            continue
        downloaded += was_downloaded
        status = "downloaded" if was_downloaded else "up to date"
        size = human_size((args.dest / source.filename).stat().st_size)
        print(f"{source.filename:<{width}}  {status:<10}  {size:>9}")
    up_to_date = len(sources) - downloaded - failed
    print(
        f"{len(sources)} source{'' if len(sources) == 1 else 's'}: "
        f"{downloaded} downloaded, {up_to_date} up to date, {failed} failed"
    )
    return 1 if failed else 0


def run_show(args: argparse.Namespace) -> int:
    page, count = read_page(args.file, args.page)
    print(f"{args.file.name}, page {page.number} of {count}")
    print()
    print(page.text if page.text else "(no text on this page)")
    return 0


def run_sections(args: argparse.Namespace) -> int:
    sections, origin = find_sections(args.file)
    width = len(str(max((section.page for section in sections), default=0)))
    for section in sections:
        indent = "  " * (section.level - 1)
        print(f"p. {section.page:>{width}}  {indent}{section.title}")
    source = "the PDF outline" if origin == "outline" else "headings detected in the text"
    print(f"{len(sections)} section{'' if len(sections) == 1 else 's'}, from {source}")
    return 0


def run_chunks(args: argparse.Namespace) -> int:
    pages = read_pages(args.file)  # the slow part: read once, used twice
    sections, _ = choose_sections(pages, read_outline(args.file))
    chunks = chunk_document(args.file.name, pages, sections, args.max_words, args.overlap)
    if not args.stats:
        for chunk in chunks:
            pages = f"p. {chunk.page_start}" + (
                f"-{chunk.page_end}" if chunk.page_end != chunk.page_start else ""
            )
            preview = chunk.text if len(chunk.text) <= 70 else f"{chunk.text[:67]}..."
            print(f"{chunk.id}  {pages:<10}  {preview}")
    sizes = sorted(len(chunk.text.split()) for chunk in chunks)
    print(f"{len(chunks)} chunk{'' if len(chunks) == 1 else 's'} in {len(sections)} sections")
    if args.stats and sizes:
        print(f"words per chunk: min {sizes[0]}, median {median(sizes):g}, max {sizes[-1]}")
        spanning = sum(chunk.page_end != chunk.page_start for chunk in chunks)
        print(f"chunks over two or more pages: {spanning}")
    return 0


def run_load_machines(args: argparse.Namespace) -> int:
    count = load_ai4i(args.zip, args.db)
    print(f"{count} readings loaded into {args.db}")
    return 0


def run_sql(args: argparse.Namespace) -> int:
    try:
        result = run_query(args.db, args.query, max_rows=args.max_rows)
    except SqlError as error:
        print(f"ieka: refused: {error}", file=sys.stderr)
        return 1
    cells = [[("NULL" if value is None else str(value)) for value in row] for row in result.rows]
    widths = [
        max([len(name)] + [len(row[n]) for row in cells]) for n, name in enumerate(result.columns)
    ]
    header = zip(result.columns, widths, strict=True)
    print("  ".join(name.ljust(width) for name, width in header).rstrip())
    print("  ".join("-" * width for width in widths))
    for row in cells:
        line = zip(row, widths, strict=True)
        print("  ".join(value.ljust(width) for value, width in line).rstrip())
    count = len(result.rows)
    more = f", stopped at the limit of {args.max_rows}" if result.truncated else ""
    print(f"{count} row{'' if count == 1 else 's'}{more}")
    return 0


def pages_label(first: int, last: int) -> str:
    return f"p. {first}" if first == last else f"p. {first}-{last}"


def run_index(args: argparse.Namespace) -> int:
    chunks = build_chunks(args.root)
    write_chunks(args.out, chunks)
    documents = len({chunk.document for chunk in chunks})
    print(
        f"{len(chunks)} chunk{'' if len(chunks) == 1 else 's'} from "
        f"{documents} document{'' if documents == 1 else 's'} written to {args.out}"
    )
    return 0


def run_embed(args: argparse.Namespace) -> int:
    chunks = read_chunks(args.index)
    embedder = make_embedder(args.embedder)
    with QdrantStore.open(args.store, embedder.name, embedder.dimension) as store:
        report = sync_vectors(chunks, embedder, store)
    print(
        f"{len(chunks)} chunks: {report.added} embedded, {report.kept} kept, "
        f"{report.removed} removed ({embedder.name}, {embedder.dimension} dimensions)"
    )
    return 0


def run_search(args: argparse.Namespace) -> int:
    with open_searcher(args.index, args.mode, args.store, args.embedder) as search:
        hits = search(args.query, args.k)
    for rank, hit in enumerate(hits, 1):
        chunk = hit.chunk
        place = pages_label(chunk.page_start, chunk.page_end)
        section = chunk.section or "(before the first section)"
        score = f"{hit.score:.2f}" if args.mode == "bm25" else f"{hit.score:.4f}"
        print(f"{rank:>2}  {score}  {chunk.document}  {place}  {section}")
        preview = chunk.text if len(chunk.text) <= 110 else f"{chunk.text[:107]}..."
        print(f"    {preview}")
    print(f"{len(hits)} result{'' if len(hits) == 1 else 's'}")
    return 0


def make_provider(model: str) -> LlmProvider:
    return AnthropicProvider(model)


def trace_line(answer: Answer) -> str:
    trace = answer.trace
    assert trace is not None
    cost = "cost unknown" if trace.cost_usd is None else f"${trace.cost_usd:.4f}"
    steps = ", ".join(f"{step.name} {step.seconds:.2f} s" for step in trace.steps)
    return f"{steps}; {trace.input_tokens} tokens in, {trace.output_tokens} out; {cost}"


def run_stats(args: argparse.Namespace) -> int:
    stats = read_stats(args.traces)
    print(f"{stats.questions} questions, {stats.refusals} refused")
    print(f"time: {stats.p50_seconds:.2f} s at the median, {stats.p95_seconds:.2f} s at p95")
    print(f"tokens: {stats.input_tokens} in, {stats.output_tokens} out")
    unpriced = f" ({stats.unpriced} questions have no known price)" if stats.unpriced else ""
    print(f"cost: ${stats.cost_usd:.4f}{unpriced}")
    return 0


def print_answer(answer: Answer) -> None:
    print(answer.text)
    if answer.refusal:
        print(f"\n(reason: {answer.refusal})")
        return
    print("\nSources")
    for item in answer.evidence:
        if item.chunk:
            chunk = item.chunk
            place = pages_label(chunk.page_start, chunk.page_end)
            section = chunk.section or "(before the first section)"
            print(f"[{item.label}] {chunk.document}, {place}, {section}")
        elif item.result:
            result = item.result
            print(f"[{item.label}] SQL: {result.sql}")
            print("     " + " | ".join(result.columns))
            for row in result.rows[:10]:
                print(
                    "     " + " | ".join("NULL" if value is None else str(value) for value in row)
                )
            if len(result.rows) > 10 or result.truncated:
                print(f"     ... {len(result.rows)} rows in all, the first 10 shown")


def run_ask(args: argparse.Namespace) -> int:
    provider = make_provider(args.model)
    with open_searcher(args.index, args.retrieval, args.store, args.embedder) as search:
        answer = Agent(provider, search, args.db, top_k=args.k).ask(args.question)
    print_answer(answer)
    if args.trace:
        print(f"\n{trace_line(answer)}")
    try:
        append_trace(args.traces, args.question, answer)
    except OSError as error:
        print(f"ieka: warning: the trace was not saved: {error}", file=sys.stderr)
    return 0


def run_eval_retrieval(args: argparse.Namespace) -> int:
    golden = load_golden(args.golden)
    modes = list(dict.fromkeys(args.mode or ["bm25"]))
    scores: dict[str, dict[str, float]] = {}
    for mode in modes:
        with open_searcher(args.index, mode, args.store, args.embedder) as search:
            report = score_retrieval(golden.documents, search)
        # The embedder is part of the name: scores of two models must never be compared.
        name = mode if mode == "bm25" else f"{mode}-{args.embedder}"
        scores[name] = report.metrics()
        line = "  ".join(f"{metric} {value:.3f}" for metric, value in report.metrics().items())
        print(f"{name:<12}  {line}")
        if report.missed:
            print(f"{'':<12}  missed: {', '.join(report.missed)}")
    print(f"{len(golden.documents)} document questions")
    if args.write_baseline:
        write_baseline(args.baseline, scores, len(golden.documents))
        print(f"baseline written to {args.baseline}")
    elif args.gate:
        problems = compare(read_baseline(args.baseline), scores, len(golden.documents))
        for problem in problems:
            print(f"ieka: gate: {problem}", file=sys.stderr)
        if problems:
            return 1
        print("gate passed")
    return 0


def run_eval_sql(args: argparse.Namespace) -> int:
    golden = load_golden(args.golden)
    wrong = check_data(golden.data, args.db)
    for identifier in wrong:
        print(f"ieka: gate: wrong rows for {identifier}", file=sys.stderr)
    print(f"{len(golden.data) - len(wrong)} of {len(golden.data)} data questions correct")
    return 1 if wrong else 0


def run_eval_answers(args: argparse.Namespace) -> int:
    golden = load_golden(args.golden)
    provider = make_provider(args.model)
    with open_searcher(args.index, args.retrieval, args.store, args.embedder) as search:
        agent = Agent(provider, search, args.db, top_k=args.k)
        report = score_answers(golden, agent, provider, lambda i: print(i, file=sys.stderr))
    print(f"model {args.model}, retrieval {args.retrieval}")
    for name, value in report.metrics().items():
        print(f"{name:<18} {value:.3f}")
    return 0


def run_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from ieka.api.app import LOCAL_HOSTS, Settings, create_app
    except ImportError as error:
        raise ImportError('the server needs FastAPI: pip install -e ".[api]"') from error
    # Checked here so a missing file is one line on stderr, not a server traceback.
    with open_searcher(args.index, args.retrieval, args.store, args.embedder):
        pass
    try:
        provider: LlmProvider | None = make_provider(args.model)
    except ImportError as error:
        print(f"ieka: no language model, /api/ask is off: {error}", file=sys.stderr)
        provider = None
    web = args.web if args.web.is_dir() else None
    settings = Settings(
        index=args.index,
        database=args.db,
        store=args.store,
        embedder=args.embedder,
        retrieval=args.retrieval,
        model=args.model,
        traces=args.traces,
        web=web,
        hosts=(*LOCAL_HOSTS, *args.allow_host),
    )
    uvicorn.run(create_app(settings, provider), host=args.host, port=args.port)
    return 0


def add_serve_parser(commands: argparse._SubParsersAction) -> None:
    serve = commands.add_parser("serve", help="answer over HTTP, with the web page")
    add_search_files(serve)
    serve.add_argument("--host", default="127.0.0.1", help="default: %(default)s")
    serve.add_argument("--port", type=int, default=8000, help="default: %(default)s")
    serve.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="another host name the server answers to, repeatable",
    )
    serve.add_argument("--retrieval", choices=list(MODES), default="bm25", help="%(default)s")
    serve.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    serve.add_argument("--db", type=Path, default=DEFAULT_DB, help="default: %(default)s")
    serve.add_argument("--traces", type=Path, default=DEFAULT_TRACES, help="default: %(default)s")
    serve.add_argument(
        "--web", type=Path, default=Path("web/dist"), help="built web page, default: %(default)s"
    )
    serve.set_defaults(handler=run_serve)


def add_search_files(command: argparse.ArgumentParser) -> None:
    command.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="default: %(default)s")
    command.add_argument(
        "--store", type=str, default=str(DEFAULT_STORE), help="default: %(default)s"
    )
    command.add_argument(
        "--embedder", choices=sorted(EMBEDDERS), default=DEFAULT_EMBEDDER, help="%(default)s"
    )


def add_eval_parser(commands: argparse._SubParsersAction) -> None:
    evaluate = commands.add_parser("eval", help="score the assistant on the golden questions")
    kinds = evaluate.add_subparsers(dest="kind", required=True)
    modes = list(MODES)

    retrieval = kinds.add_parser("retrieval", help="does search find the right pages?")
    add_search_files(retrieval)
    retrieval.add_argument(
        "--golden", type=Path, default=DEFAULT_GOLDEN, help="default: %(default)s"
    )
    retrieval.add_argument("--mode", action="append", choices=modes, help="repeatable")
    retrieval.add_argument(
        "--baseline", type=Path, default=DEFAULT_BASELINE, help="default: %(default)s"
    )
    action = retrieval.add_mutually_exclusive_group()
    action.add_argument("--gate", action="store_true", help="fail if a score fell")
    action.add_argument("--write-baseline", action="store_true", help="record these scores")
    retrieval.set_defaults(handler=run_eval_retrieval)

    sql = kinds.add_parser("sql", help="does the machine data still say the same?")
    sql.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="default: %(default)s")
    sql.add_argument("--db", type=Path, default=DEFAULT_DB, help="default: %(default)s")
    sql.set_defaults(handler=run_eval_sql)

    answers = kinds.add_parser("answers", help="score the answers (calls the model: costs money)")
    add_search_files(answers)
    answers.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="default: %(default)s")
    answers.add_argument("--retrieval", choices=modes, default="hybrid", help="%(default)s")
    answers.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    answers.add_argument("-k", type=int, default=5, help="passages (default: %(default)s)")
    answers.add_argument("--db", type=Path, default=DEFAULT_DB, help="default: %(default)s")
    answers.set_defaults(handler=run_eval_answers)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ieka", description="Industrial Knowledge Assistant")
    commands = parser.add_subparsers(dest="command", required=True)

    discover = commands.add_parser("discover", help="list the documents the assistant can read")
    discover.add_argument("root", type=Path, help="folder to search, recursively")
    discover.add_argument(
        "--ext",
        action="append",
        metavar="EXT",
        help="extension to include, repeatable (default: pdf, txt, docx)",
    )
    discover.set_defaults(handler=run_discover)

    fetch = commands.add_parser("fetch", help="download the corpus and verify every file")
    fetch.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifest.toml"),
        help="list of sources (default: %(default)s)",
    )
    fetch.add_argument(
        "--dest",
        type=Path,
        default=Path("data/raw"),
        help="folder to download into (default: %(default)s)",
    )
    fetch.set_defaults(handler=run_fetch)

    show = commands.add_parser("show", help="print the text of one page of a PDF")
    show.add_argument("file", type=Path, help="the PDF to read")
    show.add_argument(
        "--page", type=int, required=True, help="1-based, as a PDF viewer counts pages"
    )
    show.set_defaults(handler=run_show)

    sections = commands.add_parser("sections", help="print the outline of a PDF")
    sections.add_argument("file", type=Path, help="the PDF to read")
    sections.set_defaults(handler=run_sections)

    chunks = commands.add_parser("chunks", help="cut a PDF into section-aware chunks")
    chunks.add_argument("file", type=Path, help="the PDF to read")
    chunks.add_argument("--stats", action="store_true", help="only print the size statistics")
    chunks.add_argument(
        "--max-words", type=int, default=MAX_WORDS, help="chunk size (default: %(default)s)"
    )
    chunks.add_argument(
        "--overlap",
        type=int,
        default=OVERLAP_WORDS,
        help="words repeated between neighbouring chunks (default: %(default)s)",
    )
    chunks.set_defaults(handler=run_chunks)

    load = commands.add_parser("load-machines", help="load the AI4I sensor data into SQLite")
    load.add_argument(
        "--zip",
        type=Path,
        default=Path("data/raw/ai4i2020.zip"),
        help="the dataset as downloaded (default: %(default)s)",
    )
    load.add_argument(
        "--db", type=Path, default=DEFAULT_DB, help="database to create (default: %(default)s)"
    )
    load.set_defaults(handler=run_load_machines)

    sql = commands.add_parser("sql", help="run one read-only SQL query on the machine data")
    sql.add_argument(
        "query", help='for example "SELECT type, COUNT(*) FROM readings GROUP BY type"'
    )
    sql.add_argument("--db", type=Path, default=DEFAULT_DB, help="default: %(default)s")
    sql.add_argument(
        "--max-rows", type=int, default=MAX_ROWS, help="rows shown at most (default: %(default)s)"
    )
    sql.set_defaults(handler=run_sql)

    index = commands.add_parser("index", help="cut every PDF of a folder into chunks, for search")
    index.add_argument(
        "root", type=Path, nargs="?", default=Path("data/raw"), help="default: %(default)s"
    )
    index.add_argument(
        "--out", type=Path, default=DEFAULT_INDEX, help="file to write (default: %(default)s)"
    )
    index.set_defaults(handler=run_index)

    embed = commands.add_parser("embed", help="give every chunk a vector, for search by meaning")
    embed.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="default: %(default)s")
    embed.add_argument(
        "--store",
        type=str,
        default=str(DEFAULT_STORE),
        help="folder or server URL, default: %(default)s",
    )
    embed.add_argument(
        "--embedder",
        choices=sorted(EMBEDDERS),
        default=DEFAULT_EMBEDDER,
        help="model that makes the vectors (default: %(default)s)",
    )
    embed.set_defaults(handler=run_embed)

    search = commands.add_parser("search", help="find the chunks that match some keywords")
    search.add_argument("query", help='for example "remote access"')
    search.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="default: %(default)s")
    search.add_argument("-k", type=int, default=5, help="results shown (default: %(default)s)")
    search.add_argument(
        "--mode",
        choices=["bm25", "vector", "hybrid"],
        default="bm25",
        help="keywords, meaning, or both fused by rank (default: %(default)s)",
    )
    search.add_argument(
        "--store",
        type=str,
        default=str(DEFAULT_STORE),
        help="folder or server URL, default: %(default)s",
    )
    search.add_argument(
        "--embedder",
        choices=sorted(EMBEDDERS),
        default=DEFAULT_EMBEDDER,
        help="model that embeds the question (default: %(default)s)",
    )
    search.set_defaults(handler=run_search)

    ask = commands.add_parser(
        "ask", help="answer a question from the documents and the machine data"
    )
    ask.add_argument("question", help='for example "What does NIST recommend for remote access?"')
    ask.add_argument(
        "--retrieval",
        choices=["bm25", "vector", "hybrid"],
        default="bm25",
        help="how the documents are searched (default: %(default)s)",
    )
    ask.add_argument("--model", default=DEFAULT_MODEL, help="default: %(default)s")
    ask.add_argument("-k", type=int, default=5, help="passages retrieved (default: %(default)s)")
    ask.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="default: %(default)s")
    ask.add_argument("--db", type=Path, default=DEFAULT_DB, help="default: %(default)s")
    ask.add_argument(
        "--store",
        type=str,
        default=str(DEFAULT_STORE),
        help="folder or server URL, default: %(default)s",
    )
    ask.add_argument(
        "--embedder",
        choices=sorted(EMBEDDERS),
        default=DEFAULT_EMBEDDER,
        help="model that embeds the question (default: %(default)s)",
    )
    ask.add_argument("--trace", action="store_true", help="also print time, tokens and cost")
    ask.add_argument("--traces", type=Path, default=DEFAULT_TRACES, help="default: %(default)s")
    ask.set_defaults(handler=run_ask)

    stats = commands.add_parser("stats", help="total time, tokens and cost of the questions asked")
    stats.add_argument("--traces", type=Path, default=DEFAULT_TRACES, help="default: %(default)s")
    stats.set_defaults(handler=run_stats)

    add_eval_parser(commands)
    add_serve_parser(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Document text holds characters a Windows console (cp1252) cannot encode, such as the
    # U+FFFD that pypdf emits for unmapped glyphs. Print a "?" instead of crashing.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, ImportError, ProviderError) as error:
        print(f"ieka: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

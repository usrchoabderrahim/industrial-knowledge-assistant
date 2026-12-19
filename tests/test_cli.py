import hashlib
import io
import zipfile

import pytest

from ieka.cli import human_size, main
from ieka.contracts import Completion


@pytest.fixture(autouse=True)
def traces_stay_out_of_the_repository(tmp_path, monkeypatch):
    monkeypatch.setattr("ieka.cli.DEFAULT_TRACES", tmp_path / "traces.jsonl")


def test_discover_lists_files_and_count(tmp_path, capsys):
    (tmp_path / "manual.pdf").write_bytes(b"x" * 2048)
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "pump.txt").write_bytes(b"hi")

    assert main(["discover", str(tmp_path)]) == 0

    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0].split() == ["manual.pdf", "2.0", "KB"]
    assert lines[1].split() == ["notes/pump.txt", "2", "B"]
    assert lines[-1] == "2 files"
    assert err == ""


def test_discover_ext_option_filters(tmp_path, capsys):
    (tmp_path / "a.pdf").write_bytes(b"x")
    (tmp_path / "b.txt").write_bytes(b"x")

    assert main(["discover", str(tmp_path), "--ext", "txt"]) == 0

    out, _ = capsys.readouterr()
    assert "b.txt" in out
    assert "a.pdf" not in out
    assert out.splitlines()[-1] == "1 file"


def test_discover_missing_folder_fails_on_stderr(tmp_path, capsys):
    missing = tmp_path / "nope"

    assert main(["discover", str(missing)]) == 1

    out, err = capsys.readouterr()
    assert out == ""
    assert "nope" in err


def test_unknown_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["fly"])
    assert exit_info.value.code == 2


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 B"),
        (999, "999 B"),
        (1000, "1.0 KB"),
        (8_500_000, "8.5 MB"),
        (2 * 10**12, "2000.0 GB"),
    ],
)
def test_human_size(size, expected):
    assert human_size(size) == expected


def write_manifest(folder, content: bytes, filename: str = "manual.pdf") -> str:
    path = folder / "manifest.toml"
    path.write_text(
        "[[source]]\n"
        f"filename = '{filename}'\n"
        "url = 'https://example.org/manual.pdf'\n"
        f"sha256 = '{hashlib.sha256(content).hexdigest()}'\n"
        "license = 'Public domain'\n"
        "source_page = 'https://example.org/manual'\n",
        encoding="utf-8",
    )
    return str(path)


def serve(monkeypatch, content: bytes) -> None:
    monkeypatch.setattr("ieka.ingestion.fetch.open_url", lambda url: io.BytesIO(content))


def test_fetch_downloads_then_reports_up_to_date(tmp_path, capsys, monkeypatch):
    manifest = write_manifest(tmp_path, b"x" * 2048)
    serve(monkeypatch, b"x" * 2048)
    command = ["fetch", "--manifest", manifest, "--dest", str(tmp_path / "raw")]

    assert main(command) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[0].split() == ["manual.pdf", "downloaded", "2.0", "KB"]
    assert out.splitlines()[-1] == "1 source: 1 downloaded, 0 up to date, 0 failed"
    assert err == ""

    assert main(command) == 0
    out, _ = capsys.readouterr()
    assert out.splitlines()[-1] == "1 source: 0 downloaded, 1 up to date, 0 failed"


def test_fetch_failure_goes_to_stderr_and_exits_1(tmp_path, capsys, monkeypatch):
    manifest = write_manifest(tmp_path, b"expected")
    serve(monkeypatch, b"something else")

    assert main(["fetch", "--manifest", manifest, "--dest", str(tmp_path / "raw")]) == 1

    out, err = capsys.readouterr()
    assert out.splitlines()[-1] == "1 source: 0 downloaded, 0 up to date, 1 failed"
    assert "manual.pdf" in err
    assert "checksum" in err


def test_fetch_with_a_bad_manifest_fails_cleanly(tmp_path, capsys):
    manifest = write_manifest(tmp_path, b"x", filename="../escape.pdf")

    assert main(["fetch", "--manifest", manifest, "--dest", str(tmp_path / "raw")]) == 1

    out, err = capsys.readouterr()
    assert out == ""
    assert "filename" in err


def test_show_prints_one_page_with_its_position(make_pdf, capsys):
    path = make_pdf([["Cover"], ["2.1. Evolution of OT", "Text of the section."]])

    assert main(["show", str(path), "--page", "2"]) == 0

    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "doc.pdf, page 2 of 2",
        "",
        "2.1. Evolution of OT",
        "Text of the section.",
    ]
    assert err == ""


def test_show_says_so_when_a_page_has_no_text(make_pdf, capsys):
    path = make_pdf([[]])

    assert main(["show", str(path), "--page", "1"]) == 0

    assert capsys.readouterr().out.splitlines()[-1] == "(no text on this page)"


def test_show_a_page_out_of_range_fails_on_stderr(make_pdf, capsys):
    path = make_pdf([["only page"]])

    assert main(["show", str(path), "--page", "5"]) == 1

    out, err = capsys.readouterr()
    assert out == ""
    assert "page 5 does not exist, it has 1" in err


def test_sections_prints_the_outline_indented_by_level(make_pdf, capsys):
    path = make_pdf(
        [["x"]] * 12,
        outline=[("1. Introduction", 1, 1), ("1.1. Scope", 2, 2), ("2. Pumps", 12, 1)],
    )

    assert main(["sections", str(path)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "p.  1  1. Introduction",
        "p.  2    1.1. Scope",
        "p. 12  2. Pumps",
        "3 sections, from the PDF outline",
    ]


def test_sections_says_when_headings_come_from_the_text(make_pdf, capsys):
    path = make_pdf([["THERMOCOUPLES", "Two metals joined at one end."]])

    assert main(["sections", str(path)]) == 0

    assert capsys.readouterr().out.splitlines()[-1] == (
        "1 section, from headings detected in the text"
    )


def test_chunks_lists_each_chunk_with_its_pages(make_pdf, capsys):
    path = make_pdf([["PUMPS", "Pumps move fluid."], ["VALVES", "Valves stop it."], ["Fans too."]])

    assert main(["chunks", str(path)]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ", 1)[1].strip() for line in lines[:2]] == [
        "p. 1        PUMPS Pumps move fluid.",
        "p. 2-3      VALVES Valves stop it. Fans too.",
    ]
    assert lines[-1] == "2 chunks in 2 sections"


def test_chunks_stats_prints_sizes_only(make_pdf, capsys):
    path = make_pdf([["PUMPS", "one two three four five six seven eight nine ten."]])

    assert main(["chunks", str(path), "--stats", "--max-words", "6", "--overlap", "2"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "3 chunks in 1 sections",
        "words per chunk: min 3, median 6, max 6",
        "chunks over two or more pages: 0",
    ]


def test_chunks_refuses_an_overlap_as_long_as_a_chunk(make_pdf, capsys):
    path = make_pdf([["PUMPS", "Text."]])

    assert main(["chunks", str(path), "--max-words", "5", "--overlap", "5"]) == 1

    assert "max_words" in capsys.readouterr().err


def write_ai4i_zip(folder):
    header = (
        "UDI,Product ID,Type,Air temperature [K],Process temperature [K],"
        "Rotational speed [rpm],Torque [Nm],Tool wear [min],Machine failure,TWF,HDF,PWF,OSF,RNF"
    )
    rows = [
        "1,M14860,M,298.1,308.6,1551,42.8,0,0,0,0,0,0,0",
        "2,L47181,L,298.2,308.7,1408,46.3,3,1,1,0,0,0,0",
    ]
    path = folder / "ai4i2020.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ai4i2020.csv", "﻿" + "\r\n".join([header, *rows]) + "\r\n")
    return path


def test_load_machines_then_sql_prints_a_table(tmp_path, capsys):
    db = str(tmp_path / "machines.db")
    assert main(["load-machines", "--zip", str(write_ai4i_zip(tmp_path)), "--db", db]) == 0
    assert capsys.readouterr().out == f"2 readings loaded into {db}\n"

    query = "SELECT type, tool_wear_min FROM readings WHERE machine_failure = 1"
    assert main(["sql", query, "--db", db]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "type  tool_wear_min",
        "----  -------------",
        "L     3",
        "1 row",
    ]


def test_sql_says_when_rows_were_cut(tmp_path, capsys):
    db = str(tmp_path / "machines.db")
    main(["load-machines", "--zip", str(write_ai4i_zip(tmp_path)), "--db", db])
    capsys.readouterr()

    assert main(["sql", "SELECT udi FROM readings", "--db", db, "--max-rows", "1"]) == 0

    assert capsys.readouterr().out.splitlines()[-1] == "1 row, stopped at the limit of 1"


def test_sql_refuses_a_write_on_stderr(tmp_path, capsys):
    db = str(tmp_path / "machines.db")
    main(["load-machines", "--zip", str(write_ai4i_zip(tmp_path)), "--db", db])
    capsys.readouterr()

    assert main(["sql", "DELETE FROM readings", "--db", db]) == 1

    out, err = capsys.readouterr()
    assert out == ""
    assert err == "ieka: refused: not authorized\n"


def test_index_then_search_prints_the_best_chunks_with_page_and_section(tmp_path, make_pdf, capsys):
    make_pdf([["PUMPS", "Pumps move fluid."], ["VALVES", "Valves stop fluid, seal tight."]])
    index = str(tmp_path / "out" / "chunks.jsonl")

    assert main(["index", str(tmp_path), "--out", index]) == 0
    assert capsys.readouterr().out.splitlines() == ["2 chunks from 1 document written to " + index]

    assert main(["search", "valves seal", "--index", index]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split("  ")[2:] == ["doc.pdf", "p. 2", "VALVES"]
    assert lines[1] == "    VALVES Valves stop fluid, seal tight."
    assert lines[-1] == "1 result"


def test_search_says_when_nothing_matches(tmp_path, make_pdf, capsys):
    make_pdf([["PUMPS", "Pumps move fluid."]])
    index = str(tmp_path / "chunks.jsonl")
    main(["index", str(tmp_path), "--out", index])
    capsys.readouterr()

    assert main(["search", "turbine", "--index", index]) == 0

    assert capsys.readouterr().out.splitlines() == ["0 results"]


def test_search_without_an_index_says_how_to_build_one(tmp_path, capsys):
    assert main(["search", "pump", "--index", str(tmp_path / "missing.jsonl")]) == 1

    assert "ieka index" in capsys.readouterr().err


def test_search_k_limits_the_results(tmp_path, make_pdf, capsys):
    make_pdf([["PUMPS", "Pumps move fluid."], ["VALVES", "Pumps and valves."]])
    index = str(tmp_path / "chunks.jsonl")
    main(["index", str(tmp_path), "--out", index])
    capsys.readouterr()

    assert main(["search", "pumps", "-k", "1", "--index", index]) == 0

    assert capsys.readouterr().out.splitlines()[-1] == "1 result"


def build_index(tmp_path, make_pdf):
    make_pdf(
        [
            ["PUMPS", "Pumps move fluid through the plant."],
            ["VALVES", "Valves stop fluid, seal tight."],
        ]
    )
    index = str(tmp_path / "chunks.jsonl")
    main(["index", str(tmp_path), "--out", index])
    return index


def test_embed_reports_what_it_embedded_then_what_it_kept(tmp_path, make_pdf, capsys):
    index = build_index(tmp_path, make_pdf)
    store = str(tmp_path / "qdrant")
    capsys.readouterr()

    assert main(["embed", "--embedder", "hash", "--index", index, "--store", store]) == 0
    first = capsys.readouterr().out
    assert main(["embed", "--embedder", "hash", "--index", index, "--store", store]) == 0
    second = capsys.readouterr().out

    assert first == "2 chunks: 2 embedded, 0 kept, 0 removed (hash-256, 256 dimensions)\n"
    assert second == "2 chunks: 0 embedded, 2 kept, 0 removed (hash-256, 256 dimensions)\n"


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_search_by_vector_and_hybrid_find_the_chunk_with_page_and_section(
    tmp_path, make_pdf, capsys, mode
):
    index = build_index(tmp_path, make_pdf)
    store = str(tmp_path / "qdrant")
    main(["embed", "--embedder", "hash", "--index", index, "--store", store])
    capsys.readouterr()

    code = main(
        [
            "search",
            "valves seal",
            "--mode",
            mode,
            "--embedder",
            "hash",
            "-k",
            "1",
            "--index",
            index,
            "--store",
            store,
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert lines[0].split("  ")[2:] == ["doc.pdf", "p. 2", "VALVES"]
    assert lines[-1] == "1 result"


def test_search_by_meaning_without_a_store_says_how_to_build_one(tmp_path, make_pdf, capsys):
    index = build_index(tmp_path, make_pdf)
    capsys.readouterr()

    code = main(
        [
            "search",
            "pump",
            "--mode",
            "hybrid",
            "--embedder",
            "hash",
            "--index",
            index,
            "--store",
            str(tmp_path / "missing"),
        ]
    )

    assert code == 1
    assert "ieka embed" in capsys.readouterr().err


class CannedProvider:
    """Routes to the documents, then answers citing the first passage."""

    def __init__(self, answer_reply: str) -> None:
        self.replies = ['{"documents": true, "sql": null}', answer_reply]

    def complete(self, system, user):
        return Completion(self.replies.pop(0), "claude-opus-5-5", 1000, 100)


def test_ask_prints_the_answer_and_its_sources(tmp_path, make_pdf, capsys, monkeypatch):
    index = build_index(tmp_path, make_pdf)
    capsys.readouterr()
    provider = CannedProvider('{"answer": "Valves seal tight.", "citations": ["D1"]}')
    monkeypatch.setattr("ieka.cli.make_provider", lambda model: provider)

    assert main(["ask", "valves seal", "--index", index, "-k", "1"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "Valves seal tight.",
        "",
        "Sources",
        "[D1] doc.pdf, p. 2, VALVES",
    ]


def test_ask_prints_the_sql_that_ran(tmp_path, make_pdf, capsys, monkeypatch):
    main(["load-machines", "--zip", str(write_ai4i_zip(tmp_path)), "--db", str(tmp_path / "m.db")])
    sql = "SELECT type, machine_failure FROM readings ORDER BY udi"
    replies = [f'{{"documents": false, "sql": "{sql}"}}', '{"answer": "Two.", "citations": ["S1"]}']

    class Provider:
        def complete(self, system, user):
            return Completion(replies.pop(0))

    monkeypatch.setattr("ieka.cli.make_provider", lambda model: Provider())
    index = build_index(tmp_path, make_pdf)
    capsys.readouterr()

    assert main(["ask", "failures?", "--index", index, "--db", str(tmp_path / "m.db")]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[:4] == ["Two.", "", "Sources", f"[S1] SQL: {sql}"]
    assert lines[4:7] == ["     type | machine_failure", "     M | 0", "     L | 1"]


def test_ask_says_when_there_is_not_enough_evidence(tmp_path, make_pdf, capsys, monkeypatch):
    index = build_index(tmp_path, make_pdf)
    capsys.readouterr()
    provider = CannedProvider('{"answer": null, "citations": []}')
    monkeypatch.setattr("ieka.cli.make_provider", lambda model: provider)

    assert main(["ask", "valves", "--index", index]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "Not enough evidence to answer this question.",
        "",
        "(reason: the model found that the evidence does not answer the question)",
    ]


def test_ask_reports_a_provider_failure_on_stderr(tmp_path, make_pdf, capsys, monkeypatch):
    from ieka.contracts import ProviderError

    class Failing:
        def complete(self, system, user):
            raise ProviderError("the model declined the request (category: cyber)")

    monkeypatch.setattr("ieka.cli.make_provider", lambda model: Failing())
    index = build_index(tmp_path, make_pdf)
    capsys.readouterr()

    assert main(["ask", "valves", "--index", index]) == 1

    assert "category: cyber" in capsys.readouterr().err


def test_ask_without_the_sdk_says_how_to_install_it(tmp_path, make_pdf, capsys, monkeypatch):
    def missing(model):
        raise ImportError('the Anthropic provider needs the SDK: pip install -e ".[llm]"')

    monkeypatch.setattr("ieka.cli.make_provider", missing)
    index = build_index(tmp_path, make_pdf)
    capsys.readouterr()

    assert main(["ask", "valves", "--index", index]) == 1

    assert '".[llm]"' in capsys.readouterr().err


def test_ask_records_a_trace_and_prints_it_on_request(tmp_path, make_pdf, capsys, monkeypatch):
    index = build_index(tmp_path, make_pdf)
    provider = CannedProvider('{"answer": "Valves seal tight.", "citations": ["D1"]}')
    monkeypatch.setattr("ieka.cli.make_provider", lambda model: provider)
    capsys.readouterr()

    assert main(["ask", "valves seal", "--index", index, "--trace"]) == 0

    assert "2000 tokens in, 200 out; $0.0120" in capsys.readouterr().out
    assert "valves seal" in (tmp_path / "traces.jsonl").read_text(encoding="utf-8")

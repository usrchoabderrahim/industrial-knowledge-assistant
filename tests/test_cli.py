import pytest

from ieka.cli import human_size, main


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

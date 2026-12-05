"""Command line entry point: `ieka <command>`. The only layer that prints."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ieka.ingestion.discover import discover_files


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        print(f"ieka: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

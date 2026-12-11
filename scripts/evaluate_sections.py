"""Score the text-based section detector against a PDF's own outline.

    python scripts/evaluate_sections.py data/raw/NIST.SP.800-82r3.pdf

The outline, written by the publisher, is the answer key. A detected heading counts as
correct when the outline has an entry on the same page whose title matches it, numbers
ignored (pypdf drops the numbers of some NIST headings). Precision: the share of detected
headings that are correct. Recall: the share of outline entries that were detected.
"""

import sys
from pathlib import Path

from ieka.ingestion.pdf import read_outline, read_pages
from ieka.ingestion.sections import NUMBERED, detect_sections, normalize


def key(title: str) -> str:
    return normalize(NUMBERED.sub(r"\2", title.strip()))


def same(detected: str, expected: str) -> bool:
    found, wanted = key(detected), key(expected)
    return bool(found) and (found == wanted or (wanted.startswith(found) and len(found) >= 12))


def main(path: Path) -> None:
    outline = read_outline(path)
    if not outline:
        sys.exit(f"{path} has no outline to compare with")
    detected = detect_sections(read_pages(path))
    hits = {
        (index, entry)
        for index, section in enumerate(detected)
        for entry, (title, _, page) in enumerate(outline)
        if page == section.page and same(section.title, title)
    }
    correct = len({index for index, _ in hits})
    found = len({entry for _, entry in hits})
    precision = correct / len(detected) if detected else 0.0
    print(f"{path.name}: {len(detected)} detected, {len(outline)} in the outline")
    print(f"precision {precision:.0%} ({correct}/{len(detected)})")
    print(f"recall    {found / len(outline):.0%} ({found}/{len(outline)})")
    for level in sorted({level for _, level, _ in outline}):
        entries = [n for n, (_, lvl, _) in enumerate(outline) if lvl == level]
        level_found = sum(1 for n in entries if any(e == n for _, e in hits))
        print(f"  level {level}: {level_found}/{len(entries)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

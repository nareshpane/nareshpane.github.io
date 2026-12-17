"""Print page and line locators from private PDF research copies."""
import argparse
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def lines(page):
    """Read lines in visual order, preserving column gaps for numeric extraction."""
    rows = {}
    for x0, y0, x1, y1, word, *_ in page.get_text("words"):
        key = next((y for y in rows if abs(y - y0) <= 2.0), y0)
        rows.setdefault(key, []).append((x0, x1, word))
    result = []
    for y, words in sorted(rows.items()):
        previous = None
        words_on_line = []
        for x0, x1, word in sorted(words):
            gap = "  " if previous is not None and x0 - previous >= 9 else " "
            words_on_line.append(gap + word if words_on_line else word)
            previous = x1
        result.append((y, "".join(words_on_line)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="Basename of cached PDF")
    parser.add_argument("pattern", nargs="?", default=".")
    parser.add_argument("--pages", nargs="*", type=int)
    args = parser.parse_args()
    path, = (ROOT / "documents").rglob(args.file)
    with pymupdf.open(path) as doc:
        candidates = args.pages or range(1, len(doc) + 1)
        for num in candidates:
            for y, line in lines(doc[num - 1]):
                if re.search(args.pattern, line, re.I):
                    print(f"{num:3} {y:6.1f} {line}")

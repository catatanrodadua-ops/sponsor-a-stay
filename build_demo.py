#!/usr/bin/env python3
"""Inline model.js and app.js into index.html.

index.html is the single self-contained demo file (no external script
dependencies, works from file:// or any static host). app.js and
model.js stay in the repo as the readable sources; this script copies
their contents between the GENERATED INLINE markers in index.html.

Run after editing app.js or after train_model.py regenerates model.js:

    python3 build_demo.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ["model.js", "app.js"]


def inline(html: str, name: str) -> str:
    code = (HERE / name).read_text(encoding="utf-8").rstrip("\n")
    # A literal </script> inside the code would end the inline block
    # early; escape it the standard way (none exist today).
    code = code.replace("</script", "<\\/script")
    begin = f"/* BEGIN GENERATED INLINE: {name}"
    end = f"/* END GENERATED INLINE: {name} */"
    pattern = re.compile(
        re.escape(begin) + r"[^\n]*\n(?:.*?\n)?" + re.escape(end), re.DOTALL)
    if not pattern.search(html):
        sys.exit(f"markers for {name} not found in index.html")
    # Keep the original BEGIN line (it carries the how-to note).
    begin_line = re.search(re.escape(begin) + r"[^\n]*", html).group(0)
    replacement = f"{begin_line}\n{code}\n{end}"
    return pattern.sub(lambda _: replacement, html, count=1)


def main() -> None:
    path = HERE / "index.html"
    html = path.read_text(encoding="utf-8")
    for name in SOURCES:
        html = inline(html, name)
    if re.search(r"<script[^>]+src=", html):
        sys.exit("index.html still references an external script")
    path.write_text(html, encoding="utf-8")
    print(f"index.html rebuilt: {path.stat().st_size:,} bytes, "
          f"inlined {', '.join(SOURCES)}")


if __name__ == "__main__":
    main()

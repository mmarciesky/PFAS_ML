"""Append a section to rebuilds/ROUND25_PROGRESS_LOG.md without touching the rest.

That file has MIXED line endings and is not pure UTF-8, so it is opened in
BINARY mode: read nothing, decode nothing, append bytes. The new text is
written with CRLF, which is what the majority of the file uses, and is encoded
ASCII with errors="replace" so no character outside ASCII can be introduced.

Usage:  python search27/append_log.py search27/results/LOG_SECTION.md
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TARGET = os.path.join(ROOT, "ROUND25_PROGRESS_LOG.md")

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "results", "LOG_SECTION.md")
with open(src, "r", encoding="utf-8") as fh:
    text = fh.read()

before = os.path.getsize(TARGET)
with open(TARGET, "rb") as fh:
    fh.seek(max(0, before - 4))
    tail = fh.read()

body = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
body = body.encode("ascii", errors="replace")
lead = b"" if tail.endswith(b"\n") else b"\r\n"
with open(TARGET, "ab") as fh:
    fh.write(lead + b"\r\n" + body)
print("appended %d bytes to %s (was %d bytes, now %d)"
      % (len(body), TARGET, before, os.path.getsize(TARGET)))

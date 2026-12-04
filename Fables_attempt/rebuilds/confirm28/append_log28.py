"""Append round 28's section to ROUND25_PROGRESS_LOG.md without touching the rest.

The log has mixed line endings (some sections CRLF, some LF). Reading it as text
and writing it back would normalise every line in the file and show up as a
whole-file diff, so it is opened in binary, the new bytes are appended with the
ending that the file's LAST line already uses, and nothing else is rewritten.
"""
import os
import sys

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "ROUND25_PROGRESS_LOG.md")


def main(section_path):
    with open(section_path, "rb") as f:
        new = f.read()
    with open(LOG, "rb") as f:
        old = f.read()
    # Match the ending the file's last populated line uses.
    eol = b"\r\n" if old.rstrip(b"\r\n").endswith(b"\r") or b"\r\n" in old[-4000:] \
        else b"\n"
    new = new.replace(b"\r\n", b"\n").replace(b"\n", eol)
    sep = b"" if old.endswith((b"\n", b"\r")) else eol
    with open(LOG, "ab") as f:
        f.write(sep + eol + new)
    print("appended %d bytes to %s (eol=%r)" % (len(new), LOG, eol))


if __name__ == "__main__":
    main(sys.argv[1])

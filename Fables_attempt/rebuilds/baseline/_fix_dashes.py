"""One-off: Sections D and E wrote a literal backslash-u-2014 into the notebook
markdown instead of an em dash, so the headings render as '\\u2014' as text.
Replace it with a plain hyphen, which survives every encoding.
"""
import io
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "lib", "make_notebook.py")

with io.open(P, encoding="utf-8") as fh:
    s = fh.read()

needle = "\\\\u2014"          # four chars in the file: \ \ u 2 0 1 4 -> as written: \\u2014
n = s.count(needle)
s = s.replace(needle, "-")

with io.open(P, "w", encoding="utf-8") as fh:
    fh.write(s)

print("replaced %d occurrence(s) of the literal escape" % n)

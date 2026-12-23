#!/usr/bin/env python3
"""The Cat Clearly Did Not Knock Over That Mug - make.fun entry point.

The picture is baked ahead of time by tools/render.py (Pillow + numpy) and
shipped in this repository as entry.png.  This entry point is pure Python 3
standard library: it copies those exact bytes to the output directory, so
every run produces a byte-identical 1024x1024 PNG.
"""

import os
import struct
import sys

FILENAME = "entry.png"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SIDE = 1024
MAX_BYTES = 1024 * 1024


def output_dir():
    """Where the grader wants the picture."""
    return os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"


def check(data):
    """Confirm the shipped bytes still satisfy the gate before writing them."""
    if not data.startswith(PNG_MAGIC):
        raise SystemExit("entry.png is not a PNG")
    if data[12:16] != b"IHDR":
        raise SystemExit("entry.png has no IHDR chunk")
    width, height = struct.unpack(">II", data[16:24])
    if (width, height) != (SIDE, SIDE):
        raise SystemExit("entry.png is %dx%d, expected %dx%d" % (width, height, SIDE, SIDE))
    if len(data) > MAX_BYTES:
        raise SystemExit("entry.png is %d bytes, over the %d cap" % (len(data), MAX_BYTES))
    if not data.rstrip().endswith(b"IEND\xaeB`\x82"):
        raise SystemExit("entry.png is truncated")
    return width, height


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, FILENAME)
    with open(src, "rb") as fh:
        data = fh.read()
    width, height = check(data)

    dest_dir = output_dir()
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, FILENAME)
    with open(dest, "wb") as fh:
        fh.write(data)

    sys.stdout.write("wrote %s  %dx%d  %d bytes\n" % (dest, width, height, len(data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

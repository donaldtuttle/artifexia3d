"""Check image depth and create output files that never overwrite or stay half-written."""

from contextlib import contextmanager
from pathlib import Path


@contextmanager
def new_file(path, mode="xb"):
    """Open a new file exclusively. Remove it if anything inside the block fails."""
    path = Path(path)
    f = path.open(mode)
    try:
        with f:
            yield f
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def require_8_bit(im, path):
    """Reject deeper images. Pillow opens some PNG, TIFF and Netpbm files as 8-bit."""
    depth = 8
    if im.format == "PNG":
        with Path(path).open("rb") as f:
            depth = f.read(25)[24]
    elif im.format == "TIFF":
        depth = max(im.tag_v2.get(258, (1,)))
    elif im.format == "PPM":
        # Pillow passes the header's maximum value to its scaling decoder.
        args = im.tile[0][3]
        if isinstance(args, tuple):
            depth = args[-1].bit_length()
    if depth > 8 or im.mode[0] in "IF":
        raise ValueError("Supply an 8-bit image. Convert deeper files first.")

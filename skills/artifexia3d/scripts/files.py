"""Create output files that never overwrite, follow links or survive a failed write."""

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

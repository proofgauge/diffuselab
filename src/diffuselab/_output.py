"""Publish only completed images and data files."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_output(path: str | Path, suffix: str) -> Iterator[Path]:
    """Encode beside the destination so an interrupted write leaves it intact."""
    out = Path(path)
    if out.suffix and out.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} output path")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or (out.exists() and not out.is_file()):
        raise ValueError("Output must be a regular file")
    with TemporaryDirectory(prefix=".diffuselab-", dir=out.parent) as tmp:
        staged = Path(tmp) / f"result{suffix}"
        yield staged
        if not staged.is_file() or not staged.stat().st_size:
            raise OSError("Export produced no data")
        if out.is_file():
            staged.chmod(out.stat().st_mode & 0o777)
        staged.replace(out)

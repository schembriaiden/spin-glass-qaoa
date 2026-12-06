"""Create a new directory for the requested output."""

from itertools import count
from pathlib import Path


def create_output_directory(stem: str, output_dir: Path | None) -> Path:
    """Reserve a readable default name, numbering it when already in use."""
    if output_dir is not None:
        output_dir.mkdir(parents=True)
        return output_dir

    root = Path("results")
    root.mkdir(exist_ok=True)
    for number in count(1):
        path = root / (stem if number == 1 else f"{stem}-{number}")
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return path

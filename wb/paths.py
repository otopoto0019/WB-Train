"""Repository paths and compatibility for pre-reorganization command lines."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECKS = ROOT / "data" / "decks"
CARD_POOL = ROOT / "data" / "cards" / "pool.zip"
CHECKPOINTS = ROOT / "checkpoints"
OPPONENTS = CHECKPOINTS / "opponents"
RUNS = ROOT / "runs"


def deck_path(value):
    path = Path(value)
    if not path.exists() and path.parent in (ROOT, Path(".")) and (DECKS / path.name).is_file():
        return DECKS / path.name
    return path


def checkpoint_path(value):
    path = Path(value)
    if not path.exists() and path.parent in (ROOT / "pt", Path("pt")) and (OPPONENTS / path.name).is_file():
        return OPPONENTS / path.name
    return path

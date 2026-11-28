from .base import EvalSplit, Record, ReIDDataset
from .celeb import load_celeb
from .ltcc import load_ltcc
from .prcc import load_prcc

_LOADERS = {"prcc": load_prcc, "ltcc": load_ltcc, "celeb_light": load_celeb}


def load_dataset(name: str, root: str) -> ReIDDataset:
    """Load ``prcc``, ``ltcc`` or ``celeb_light`` from ``root``."""
    try:
        return _LOADERS[name.lower()](root)
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(_LOADERS)}") from None


__all__ = ["EvalSplit", "Record", "ReIDDataset",
           "load_dataset", "load_prcc", "load_ltcc", "load_celeb"]

"""Dataset description consumed by the sampler and the evaluator."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Record:
    path: str
    pid: int       # identity label (training: contiguous 0..P-1)
    cam: int       # camera index
    clothes: int   # outfit label, unique within an identity


@dataclass
class EvalSplit:
    """Query / gallery lists and how a query's gallery is filtered.

    ``protocol``:

    * ``"market"``:      score the whole gallery (cameras are not meaningful).
    * ``"standard"``:    drop gallery items with the query's pid AND camera.
    * ``"clothes"``:     drop gallery items with the query's pid AND (camera OR clothes).
    * ``"single_shot"``: score each of ``gallery_draws`` (one gallery image per
      identity per draw) with the "market" rule and average the draws.
    """
    name: str
    query: List[Record]
    gallery: List[Record]
    protocol: str
    gallery_draws: Optional[List[List[int]]] = None   # indices into ``gallery`` per draw


@dataclass
class ReIDDataset:
    name: str
    train: List[Record]
    eval_splits: List[EvalSplit] = field(default_factory=list)
    # PRCC: (query cameras, gallery cameras) of the "camera_role" training split
    role_cams: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None

    @property
    def num_train_ids(self) -> int:
        return len({r.pid for r in self.train})


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(directory: Path) -> List[Path]:
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def relabel(records: Sequence[Record]) -> List[Record]:
    """Map identity labels of ``records`` to contiguous ids."""
    mapping = {p: i for i, p in enumerate(sorted({r.pid for r in records}))}
    return [Record(r.path, mapping[r.pid], r.cam, r.clothes) for r in records]

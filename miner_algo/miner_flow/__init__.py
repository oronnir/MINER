"""MINER: Modeling Inter- and Intra-Person Variance for Reidentification."""
from .config import MinerConfig
from .controller import VarianceController, estimate_traces, project_composition
from .data import ReIDDataset, load_dataset
from .eval import evaluate
from .loss import miner_loss
from .sampling import MinerSampler
from .trainer import MinerTrainer
from .transforms import default_transforms

__all__ = [
    "MinerConfig", "MinerTrainer", "MinerSampler", "VarianceController",
    "ReIDDataset", "load_dataset", "miner_loss", "estimate_traces", "project_composition",
    "evaluate", "default_transforms",
]
__version__ = "0.1.0"

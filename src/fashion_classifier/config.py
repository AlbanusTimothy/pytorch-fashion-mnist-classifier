from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    """Configuration for training run."""
    data_dir: Path = field(default_factory=lambda: Path("data"))
    checkpoint_path: Path = field(default_factory=lambda: Path("checkpoints/model.pt"))
    batch_size: int = 128
    epochs: int = 3
    lr: float = 1e-3
    seed: int = 42
    device: str | None = None
"""One-time dataset download. Saves Fashion-MNIST as raw uint8 tensors in data/."""
from pathlib import Path

import torch
from torchvision import datasets

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, is_train in [("train", True), ("test", False)]:

        ds = datasets.FashionMNIST(DATA_DIR / "raw", train=is_train, download=True)
        torch.save(ds.data.clone(), DATA_DIR / f"{split}_images.pt")
        torch.save(ds.targets.clone(), DATA_DIR / f"{split}_labels.pt")
        print(f"{split}: {len(ds)} images saved to {DATA_DIR}")


if __name__ == "__main__":
    main()
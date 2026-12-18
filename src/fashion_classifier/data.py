from pathlib import Path
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
    "Jeans",
    "Shorts",
    "Skirt",
    "Jacket",
    "Blazer",
    "Suit",
    "Hoodie",
    "Sweater",
    "Cardigan",
    "Tank top",
    "Polo shirt",
    "Blouse",
    "Leggings",
    "Joggers",
    "Tracksuit",
    "Jumpsuit",
    "Romper",
    "Overalls",
    "Swimsuit",
    "Bikini",
    "Underwear",
    "Socks",
    "Boots",
    "Heels",
    "Flats",
    "Loafers",
    "Sandals",
    "Slippers",
    "Trainers",
    "Backpack",
    "Handbag",
    "Wallet",
    "Clutch bag",
    "Scarf",
    "Hat",
    "Cap",
    "Belt",
    "Gloves",
    "Sunglasses",
    "Watch",
]


def load_split(data_dir: Path, split: str) -> tuple[Tensor, Tensor]:
    images = torch.load(data_dir / f"{split}_images.pt")
    labels = torch.load(data_dir / f"{split}_labels.pt")
    return images, labels


def get_dataloader(
    data_dir: Path,
    split: str,
    batch_size: int = 128,
    normalize: bool = True,
    shuffle: bool | None = None,
) -> DataLoader:
    images, labels = load_split(data_dir, split)
    x = images.float()
    if normalize:
        x = x / 255.0

    x = x.unsqueeze(1)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(TensorDataset(x, labels), batch_size=batch_size, shuffle=shuffle)
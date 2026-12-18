import random
import torch
from torch import nn

from fashion_classifier.config import TrainConfig
from fashion_classifier.data import get_dataloader
from fashion_classifier.model import SimpleCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def test_accuracy(model: SimpleCNN, loader: torch.utils.data.DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for image, labels in loader:
        predictions = model.predict(image.to(device))
        correct += (predictions == labels.to(device)).sum().item()
        total += labels.size(0)
    return correct / total


def main() -> None:
    cfg = TrainConfig()
    seed_everything(cfg.seed)

    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader = get_dataloader(cfg.data_dir, "train", batch_size=cfg.batch_size)
    test_loader = get_dataloader(cfg.data_dir, "test", batch_size=cfg.batch_size, shuffle=False)

    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            sample_count += labels.size(0)
        loss = running_loss / sample_count
        accuracy = test_accuracy(model, test_loader, device)
        print(f"Epoch {epoch}/{cfg.epochs} - train loss: {loss:,.4f} - test accuracy: {accuracy:.4f}")

    cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.checkpoint_path)
    print(f"saved checkpoint to {cfg.checkpoint_path}")


if __name__ == "__main__":
    main()
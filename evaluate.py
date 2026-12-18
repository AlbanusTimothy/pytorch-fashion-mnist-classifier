import pandas as pd
import torch

from fashion_classifier.config import TrainConfig
from fashion_classifier.data import CLASS_NAMES, get_dataloader
from fashion_classifier.model import SimpleCNN


def main() -> None:
    cfg = TrainConfig()
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    test_loader = get_dataloader(cfg.data_dir, "test", batch_size=cfg.batch_size, shuffle=False)

    model = SimpleCNN(num_classes=len(CLASS_NAMES)).to(device)
    state_dict = torch.load(cfg.checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    correct = torch.zeros(len(CLASS_NAMES), dtype=torch.long)
    total = torch.zeros(len(CLASS_NAMES), dtype=torch.long)

    with torch.no_grad():
        for images, labels in test_loader:
            labels = labels.to(device)
            predictions = model.predict(images.to(device))
            for label, prediction in zip(labels, predictions):
                class_index = label.item()
                total[class_index] += 1
                correct[class_index] += prediction.item() == class_index

    overall_accuracy = correct.sum().item() / total.sum().item()
    print(f"Overall accuracy: {overall_accuracy:.4f}")

    table = pd.DataFrame(
        {
            "class": CLASS_NAMES,
            "accuracy": [
                correct[index].item() / total[index].item()
                for index in range(len(CLASS_NAMES))
            ],
        }
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
"""
Combating Human Trafficking: Hotel Image Classification
ResNet-34 based image classifier for hotel ID prediction.

Pipeline: Preprocessing -> Dataset -> Model -> Training -> Evaluation -> Prediction
"""

import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
class Config:
    DATA_DIR = "./hotel_dataset"   # root: contains train/ subfolders per hotel_id
    OUTPUT_DIR = "./outputs"
    IMG_SIZE = 224
    BATCH_SIZE = 32
    NUM_EPOCHS = 10
    LR = 0.001                     # matches poster
    VAL_SPLIT = 0.2
    NUM_WORKERS = 4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_PATH = "./outputs/resnet34_hotel.pth"


# ----------------------------------------------------------------------
# Dataset (PyTorch Dataset class — as per poster's "Dataset Creation" step)
# ----------------------------------------------------------------------
class HotelDataset(Dataset):
    """
    Expects either:
      A) ImageFolder structure: data_dir/<hotel_id>/img.jpg
      B) CSV-driven:            data_dir/train.csv with columns [image, hotel_id]
    This class handles structure (A). For Kaggle hotel-id-2021 (CSV-driven),
    swap in the CSV-loading branch shown in load_from_csv().
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}

        # Build class list from subdirectory names (hotel IDs)
        classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

        # Collect (image_path, class_idx)
        for cls in classes:
            cls_dir = self.root_dir / cls
            for img_path in cls_dir.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def load_from_csv(csv_path, img_dir, transform):
    """Alternative loader for Kaggle hotel-id-2021 CSV format."""
    class CSVDataset(Dataset):
        def __init__(self):
            self.df = pd.read_csv(csv_path)
            self.img_dir = Path(img_dir)
            self.transform = transform
            # Encode hotel_id -> integer label
            unique_ids = sorted(self.df["hotel_id"].unique())
            self.class_to_idx = {hid: i for i, hid in enumerate(unique_ids)}
            self.idx_to_class = {i: hid for hid, i in self.class_to_idx.items()}

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            image = Image.open(self.img_dir / row["image"]).convert("RGB")
            label = self.class_to_idx[row["hotel_id"]]
            if self.transform:
                image = self.transform(image)
            return image, label

    return CSVDataset()


# ----------------------------------------------------------------------
# Preprocessing (Step 1 from poster)
# ----------------------------------------------------------------------
def get_transforms(img_size=224):
    """Resize + normalize, with light augmentation on train."""
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


# ----------------------------------------------------------------------
# Model (Step 3 from poster: ResNet-34)
# ----------------------------------------------------------------------
def build_model(num_classes, arch="resnet34", pretrained=True):
    """Build ResNet-34 (or ResNet-50) with a fresh classification head."""
    if arch == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    # Replace final FC layer for our number of hotel classes
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# ----------------------------------------------------------------------
# Training (Steps 4 & 5 from poster)
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Step 6 from poster: test on validation set."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def train(cfg):
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    train_tf, val_tf = get_transforms(cfg.IMG_SIZE)

    # Dataset + split
    full_dataset = HotelDataset(cfg.DATA_DIR, transform=train_tf)
    num_classes = len(full_dataset.class_to_idx)
    print(f"Found {len(full_dataset)} images across {num_classes} hotel classes")

    val_size = int(len(full_dataset) * cfg.VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    # Apply val transform to validation subset
    val_ds.dataset.transform = val_tf  # note: shared dataset, see note below

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE,
                              shuffle=True, num_workers=cfg.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE,
                            shuffle=False, num_workers=cfg.NUM_WORKERS)

    # Model + loss + optimizer (matches poster)
    model = build_model(num_classes, arch="resnet34").to(cfg.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LR)

    # Track metrics for the loss/accuracy graph
    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": []}

    best_val_acc = 0.0
    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg.DEVICE
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, cfg.DEVICE)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:02d}/{cfg.NUM_EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_to_idx": full_dataset.class_to_idx,
                "idx_to_class": full_dataset.idx_to_class,
            }, cfg.MODEL_PATH)

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    plot_history(history, os.path.join(cfg.OUTPUT_DIR, "training_curves.png"))
    return history


def plot_history(history, save_path):
    """Reproduce the dual-axis training loss + accuracy graph from the poster."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    color_loss = "tab:red"
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Training Loss", color=color_loss)
    ax1.plot(epochs, history["train_loss"], color=color_loss, marker="o",
             label="Training Loss")
    ax1.tick_params(axis="y", labelcolor=color_loss)

    ax2 = ax1.twinx()
    color_acc = "tab:blue"
    ax2.set_ylabel("Accuracy", color=color_acc)
    ax2.plot(epochs, history["val_acc"], color=color_acc, marker="s",
             label="Validation Accuracy")
    ax2.tick_params(axis="y", labelcolor=color_acc)

    plt.title("Training Loss and Accuracy Over Epochs")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved training curves -> {save_path}")


# ----------------------------------------------------------------------
# Prediction (Step 7 from poster)
# ----------------------------------------------------------------------
@torch.no_grad()
def predict(image_paths, model_path, device=None):
    device = device or Config.DEVICE
    checkpoint = torch.load(model_path, map_location=device)
    idx_to_class = checkpoint["idx_to_class"]

    model = build_model(num_classes=len(idx_to_class), arch="resnet34",
                        pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    _, val_tf = get_transforms(Config.IMG_SIZE)
    results = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        x = val_tf(img).unsqueeze(0).to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = probs.max(1)
        results.append({
            "image": str(path),
            "predicted_hotel_id": idx_to_class[pred_idx.item()],
            "confidence": float(conf.item()),
        })
    return results


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    parser.add_argument("--data_dir", default=Config.DATA_DIR)
    parser.add_argument("--model_path", default=Config.MODEL_PATH)
    parser.add_argument("--images", nargs="*", help="Image paths for predict mode")
    parser.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    args = parser.parse_args()

    cfg = Config()
    cfg.DATA_DIR = args.data_dir
    cfg.MODEL_PATH = args.model_path
    cfg.NUM_EPOCHS = args.epochs

    print(f"Device: {cfg.DEVICE}")

    if args.mode == "train":
        train(cfg)
    elif args.mode == "predict":
        if not args.images:
            raise SystemExit("Provide --images img1.jpg img2.jpg ...")
        results = predict(args.images, cfg.MODEL_PATH)
        for r in results:
            print(f"{r['image']} -> hotel_id={r['predicted_hotel_id']} "
                  f"(conf={r['confidence']:.3f})")


if __name__ == "__main__":
    main()

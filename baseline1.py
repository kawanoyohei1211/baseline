from pathlib import Path
from PIL import Image
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# =====================
# 設定
# =====================
DATA_ROOT = Path("data256")

NORMAL_CLASSES = {"Normal", "PTC"}
ABNORMAL_CLASSES = {"ftc", "fvptc", "med", "poor", "und"}
IGNORE_DIRS = {"凍結標本"}

# 希少症例ではこのフォルダ内のみ使用
USE_ABNORMAL_SUBDIR = "自施設"

IMG_SIZE = 224
BATCH_SIZE = 16
LATENT_DIM = 128
AE_EPOCHS = 20
DEEPSAD_EPOCHS = 20
LR = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================
# Dataset
# =====================
class ThyroidDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []

        target_classes = NORMAL_CLASSES | ABNORMAL_CLASSES

        for class_dir in self.root_dir.iterdir():
            if not class_dir.is_dir():
                continue

            class_name = class_dir.name

            if class_name not in target_classes:
                continue

            label = 0 if class_name in NORMAL_CLASSES else 1

            for img_path in class_dir.rglob("*"):
                if not img_path.is_file():
                    continue

                if any(part in IGNORE_DIRS for part in img_path.parts):
                    continue

                # 希少症例クラスは「自施設」フォルダ内だけ使う
                if class_name in ABNORMAL_CLASSES:
                    if USE_ABNORMAL_SUBDIR not in img_path.parts:
                        continue

                if img_path.suffix.lower() in [
                    ".jpg", ".jpeg", ".png",
                    ".bmp", ".tif", ".tiff"
                ]:
                    self.samples.append((img_path, label, class_name))

        print("=== Dataset Summary ===")
        print(f"Total images: {len(self.samples)}")

        for cls in sorted(target_classes):
            count = sum(1 for _, _, c in self.samples if c == cls)
            print(f"{cls}: {count}")

        known_count = sum(1 for _, y, _ in self.samples if y == 0)
        rare_count = sum(1 for _, y, _ in self.samples if y == 1)

        print(f"Known label 0: {known_count}")
        print(f"Rare  label 1: {rare_count}")
        print("=======================")

        if len(self.samples) == 0:
            raise RuntimeError(
                "画像が見つかりません。DATA_ROOT とフォルダ構成を確認してください。"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, class_name = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# =====================
# Model
# =====================
class Encoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 224 -> 112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 112 -> 56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 56 -> 28
        )

        self.fc = nn.Linear(128 * 28 * 28, latent_dim)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        z = self.fc(x)
        return z


class Decoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 128 * 28 * 28)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2),
            nn.Sigmoid()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 128, 28, 28)
        x_hat = self.decoder(x)
        return x_hat


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat


# =====================
# AutoEncoder pretraining
# =====================
def pretrain_ae(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for x, _ in train_loader:
        x = x.to(device)

        _, x_hat = model(x)
        loss = F.mse_loss(x_hat, x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# =====================
# Center calculation
# =====================
@torch.no_grad()
def compute_center(model, train_loader, device):
    model.eval()
    z_list = []

    for x, _ in train_loader:
        x = x.to(device)
        z = model.encoder(x)
        z_list.append(z)

    z_all = torch.cat(z_list, dim=0)
    c = z_all.mean(dim=0)

    eps = 1e-6
    c[(c.abs() < eps) & (c < 0)] = -eps
    c[(c.abs() < eps) & (c >= 0)] = eps

    return c


# =====================
# DeepSAD baseline training
# =====================
def deepsad_loss(z, c):
    dist = torch.sum((z - c) ** 2, dim=1)
    return torch.mean(dist)


def train_deepsad(model, train_loader, optimizer, c, device):
    model.train()
    total_loss = 0.0

    for x, _ in train_loader:
        x = x.to(device)

        z = model.encoder(x)
        loss = deepsad_loss(z, c)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# =====================
# Evaluation
# =====================
@torch.no_grad()
def predict_scores(model, data_loader, c, device):
    model.eval()

    scores = []
    labels = []

    for x, y in data_loader:
        x = x.to(device)

        z = model.encoder(x)
        dist = torch.sum((z - c) ** 2, dim=1)

        scores.extend(dist.cpu().numpy())
        labels.extend(y.numpy())

    return np.array(scores), np.array(labels)


# =====================
# Main
# =====================
def main():
    print("Device:", DEVICE)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    dataset = ThyroidDataset(
        root_dir=DATA_ROOT,
        transform=transform
    )

    # 学習には Known クラス Normal + PTC のみ使用
    train_indices = [
        i for i, (_, label, _) in enumerate(dataset.samples)
        if label == 0
    ]

    if len(train_indices) == 0:
        raise RuntimeError("Normal または PTC の画像が見つかりません。")

    train_dataset = Subset(dataset, train_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )

    # 評価①：不均衡データ
    # Normal/PTCは全て、希少症例は自施設のみ
    test_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    model = AutoEncoder(latent_dim=LATENT_DIM).to(DEVICE)

    print("=== AutoEncoder Pretraining ===")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(AE_EPOCHS):
        loss = pretrain_ae(model, train_loader, optimizer, DEVICE)
        print(f"AE Epoch [{epoch + 1}/{AE_EPOCHS}] Loss: {loss:.6f}")

    print("=== Computing center c ===")
    c = compute_center(model, train_loader, DEVICE).to(DEVICE)

    print("=== DeepSAD Training ===")
    optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=LR)

    for epoch in range(DEEPSAD_EPOCHS):
        loss = train_deepsad(model, train_loader, optimizer, c, DEVICE)
        print(f"DeepSAD Epoch [{epoch + 1}/{DEEPSAD_EPOCHS}] Loss: {loss:.6f}")

    print("=== Evaluation: Imbalanced Test Dataset ===")
    scores, labels = predict_scores(model, test_loader, c, DEVICE)

    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)

    print("ROC-AUC:", roc_auc)
    print("PR-AUC :", pr_auc)

    # =====================
    # Confusion Matrix
    # =====================
    # 閾値は学習データの異常スコア95パーセンタイル
    train_scores, _ = predict_scores(model, train_loader, c, DEVICE)
    threshold = np.percentile(train_scores, 95)

    print("Threshold:", threshold)

    preds = (scores >= threshold).astype(int)

    cm = confusion_matrix(labels, preds)

    print("=== Confusion Matrix ===")
    print(cm)
    print("[[TN, FP],")
    print(" [FN, TP]]")

    print("=== Classification Report ===")
    print(
        classification_report(
            labels,
            preds,
            target_names=[
                "Known(Normal+PTC)",
                "Rare"
            ],
            digits=4
        )
    )


if __name__ == "__main__":
    main()
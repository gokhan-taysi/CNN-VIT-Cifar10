import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ==============================================================================
# ADIM 2: MODEL KARŞILAŞTIRMASI (MEAN ± STD, CONFUSION MATRIX, SINIF METRİKLERİ)
# ==============================================================================
CFG2 = {
    "root_path": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\vize",
    "step1_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step1",
    "out_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step2",
    "batch_size": 128,
    "num_workers": 0,
}

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

os.makedirs(CFG2["out_dir"], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[ADIM 2] Cihaz: {device}")

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])
testset = torchvision.datasets.CIFAR10(
    root=CFG2["root_path"], train=False, download=False, transform=transform_test
)
test_loader = DataLoader(
    testset, batch_size=CFG2["batch_size"], shuffle=False, num_workers=CFG2["num_workers"]
)
classes = testset.classes


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CompactViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=192, depth=4, num_heads=3, mlp_ratio=2.0):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        cls_tok = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tok, tokens), dim=1) + self.pos_embed
        x = self.norm(self.encoder(x)[:, 0])
        return self.head(x)


def rebuild_model(model_name: str, num_classes: int = 10):
    if model_name == "BaselineCNN":
        return BaselineCNN(num_classes)
    if model_name == "ResNet18":
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if model_name == "TinyViT":
        return CompactViT(num_classes=num_classes)
    raise ValueError(f"Bilinmeyen model: {model_name}")


step1_csv = os.path.join(CFG2["step1_dir"], "step1_results.csv")
df_s1 = pd.read_csv(step1_csv)

per_seed_rows = []
cm_by_model = {}
reports_by_model = {}

for _, row in df_s1.iterrows():
    model_name = str(row["model"])
    seed = int(row["seed"])
    ckpt_path = str(row["ckpt_path"])

    ckpt = torch.load(ckpt_path, map_location=device)
    needs_upsample = bool(ckpt.get("needs_upsample", False))

    model = rebuild_model(model_name).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            if needs_upsample:
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            logits = model(x)
            preds.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(y.numpy())

    cm = confusion_matrix(targets, preds)
    cm_by_model.setdefault(model_name, []).append(cm)

    rep = classification_report(targets, preds, target_names=classes, output_dict=True, zero_division=0)
    reports_by_model.setdefault(model_name, []).append(rep)

    per_seed_rows.append({
        "model": model_name,
        "mode": row["mode"],
        "seed": seed,
        "params_M": row["params_M"],
        "train_sec": row["train_sec"],
        "infer_sec": row["infer_sec"],
        "acc": round(accuracy_score(targets, preds) * 100.0, 2),
        "macro_prec": round(precision_score(targets, preds, average="macro", zero_division=0) * 100.0, 2),
        "macro_rec": round(recall_score(targets, preds, average="macro", zero_division=0) * 100.0, 2),
        "macro_f1": round(f1_score(targets, preds, average="macro", zero_division=0), 4),
    })

df_eval = pd.DataFrame(per_seed_rows)
df_eval.to_csv(os.path.join(CFG2["out_dir"], "step2_per_seed_metrics.csv"), index=False)

summary = (
    df_eval.groupby(["model", "mode"])[
        ["params_M", "train_sec", "infer_sec", "acc", "macro_prec", "macro_rec", "macro_f1"]
    ]
    .agg(["mean", "std"])
)
summary.to_csv(os.path.join(CFG2["out_dir"], "step2_model_comparison_summary.csv"))

print("\n=== ADIM 2 KARŞILAŞTIRMA ÖZETİ (MEAN ± STD) ===")
print(summary.to_string())

# Her model için 3 seed toplam Confusion Matrix ve normalize edilmiş ısı haritası
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
for idx, model_name in enumerate(["BaselineCNN", "ResNet18", "TinyViT"]):
    if model_name not in cm_by_model:
        continue
    cm_sum = np.sum(cm_by_model[model_name], axis=0)
    cm_norm = cm_sum / np.clip(cm_sum.sum(axis=1, keepdims=True), 1, None)
    np.save(os.path.join(CFG2["out_dir"], f"cm_{model_name}_sum.npy"), cm_sum)

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=axes[idx],
        cbar=idx == 2,
    )
    axes[idx].set_title(f"{model_name} (3-Seed Normalize CM)")
    axes[idx].set_xlabel("Tahmin")
    axes[idx].set_ylabel("Gerçek" if idx == 0 else "")
    axes[idx].tick_params(axis="x", rotation=45)

plt.tight_layout()
cm_fig_path = os.path.join(CFG2["out_dir"], "confusion_matrices_3models.png")
plt.savefig(cm_fig_path, dpi=200)
plt.close()
print(f"\n[KAYDEDİLDİ] {cm_fig_path}")
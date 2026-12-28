import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

# ==============================================================================
# ADIM 3: BOZULMA / DAYANIKLILIK TESTLERİ (NOISE, BLUR, LOW_RES)
# ==============================================================================
CFG3 = {
    "root_path": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\vize",
    "step1_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step1",
    "out_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step3",
    "batch_size": 128,
    "num_workers": 0,
    "vit_img_size": 224,
    "noise_sigma": 0.08,
    "blur_sigma": 1.5,
    "lowres_size": 12,
}

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

os.makedirs(CFG3["out_dir"], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

testset_raw = torchvision.datasets.CIFAR10(
    root=CFG3["root_path"], train=False, download=False, transform=transforms.ToTensor()
)
raw_loader = DataLoader(
    testset_raw, batch_size=CFG3["batch_size"], shuffle=False, num_workers=CFG3["num_workers"]
)


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, num_classes),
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


def apply_corruption(x_raw: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "clean":
        return x_raw
    if mode == "gaussian_noise":
        return torch.clamp(x_raw + CFG3["noise_sigma"] * torch.randn_like(x_raw), 0.0, 1.0)
    if mode == "blur":
        return transforms.functional.gaussian_blur(
            x_raw, kernel_size=[5, 5], sigma=[CFG3["blur_sigma"], CFG3["blur_sigma"]]
        )
    if mode == "low_res":
        s = CFG3["lowres_size"]
        small = F.interpolate(x_raw, size=(s, s), mode="bilinear", align_corners=False)
        return F.interpolate(small, size=(32, 32), mode="bilinear", align_corners=False)
    raise ValueError(f"Bilinmeyen bozulma modu: {mode}")


mean_t = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1).to(device)
std_t = torch.tensor(CIFAR_STD).view(1, 3, 1, 1).to(device)
modes = ["clean", "gaussian_noise", "blur", "low_res"]

step1_csv = os.path.join(CFG3["step1_dir"], "step1_results.csv")
df_s1 = pd.read_csv(step1_csv)

rows = []
for _, r in df_s1.iterrows():
    model_name = str(r["model"])
    seed = int(r["seed"])
    ckpt = torch.load(str(r["ckpt_path"]), map_location=device)
    needs_upsample = bool(ckpt.get("needs_upsample", False))

    model = rebuild_model(model_name).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    for mode in modes:
        preds, targets = [], []
        with torch.no_grad():
            for x_raw, y in raw_loader:
                x_corr = apply_corruption(x_raw, mode).to(device)
                x_norm = (x_corr - mean_t) / std_t
                if needs_upsample:
                    x_norm = F.interpolate(
                        x_norm, size=(CFG3["vit_img_size"], CFG3["vit_img_size"]),
                        mode="bilinear", align_corners=False
                    )
                logits = model(x_norm)
                preds.extend(logits.argmax(dim=1).cpu().numpy())
                targets.extend(y.numpy())
        rows.append({
            "model": model_name,
            "seed": seed,
            "corruption": mode,
            "acc": round(accuracy_score(targets, preds) * 100.0, 2),
            "macro_f1": round(f1_score(targets, preds, average="macro", zero_division=0), 4),
        })

df_rob = pd.DataFrame(rows)
df_rob.to_csv(os.path.join(CFG3["out_dir"], "step3_robustness_runs.csv"), index=False)

summary = df_rob.groupby(["model", "corruption"])[["acc", "macro_f1"]].agg(["mean", "std"])
summary.to_csv(os.path.join(CFG3["out_dir"], "step3_robustness_summary.csv"))

plt.figure(figsize=(9.5, 5.2))
sns.barplot(data=df_rob, x="corruption", y="acc", hue="model", errorbar="sd")
plt.title("CIFAR-10 Bozulma Koşullarında Dayanıklılık (3-Seed Ortalama ± Std)")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
fig_path = os.path.join(CFG3["out_dir"], "robustness_bar.png")
plt.savefig(fig_path, dpi=200)
plt.close()

print("[TAMAM] Adım 3 çıktıları kaydedildi:", CFG3["out_dir"])
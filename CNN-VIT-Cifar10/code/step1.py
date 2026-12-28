import json
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

# ==============================================================================
# ADIM 1 AYARLARI: MODELLER & TRANSFER LEARNING (3 SEED x 5 EPOCH)
# ==============================================================================
CFG = {
    "root_path": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\vize",
    "out_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step1",
    "seeds": [42, 100, 2026],
    "epochs": 5,
    "batch_size": 128,
    "lr": 5e-4,
    "num_workers": 0,
    "models": ["BaselineCNN", "ResNet18", "TinyViT"],
    "vit_model_name": "vit_tiny_patch16_224",
    "vit_img_size": 224,
}

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

os.makedirs(CFG["out_dir"], exist_ok=True)
ckpt_dir = os.path.join(CFG["out_dir"], "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[ADIM 1] Cihaz: {device} | PyTorch: {torch.__version__} | timm: {HAS_TIMM}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 1. Veri Yükleme
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

trainset = torchvision.datasets.CIFAR10(
    root=CFG["root_path"], train=True, download=False, transform=transform_train
)
testset = torchvision.datasets.CIFAR10(
    root=CFG["root_path"], train=False, download=False, transform=transform_test
)

test_loader = DataLoader(
    testset, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["num_workers"]
)

print(f"[VERİ] Train={len(trainset)}, Test={len(testset)}, Sınıflar={len(trainset.classes)}")


# 2. Modeller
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


def build_model(name: str, num_classes: int = 10):
    if name == "BaselineCNN":
        return BaselineCNN(num_classes), False, "scratch"
    if name == "ResNet18":
        try:
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            mode = "pretrained_transfer"
        except Exception as e:
            print(f"  [UYARI] ResNet18 pretrained yüklenemedi ({e}), scratch'e dönüldü.")
            m = torchvision.models.resnet18(weights=None)
            mode = "scratch"
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m, False, mode
    if name == "TinyViT":
        if HAS_TIMM:
            try:
                m = timm.create_model(CFG["vit_model_name"], pretrained=True, num_classes=num_classes)
                return m, True, "pretrained_transfer"
            except Exception as e:
                print(f"  [UYARI] timm ViT yüklenemedi ({e}), CompactViT kullanılıyor.")
        return CompactViT(num_classes=num_classes), False, "scratch_compact_vit"
    raise ValueError(f"Bilinmeyen model: {name}")


def prep_inputs(x: torch.Tensor, needs_upsample: bool):
    if needs_upsample:
        return F.interpolate(x, size=(CFG["vit_img_size"], CFG["vit_img_size"]), mode="bilinear", align_corners=False)
    return x


def eval_model(model, loader, needs_upsample: bool):
    model.eval()
    preds, targets = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x = prep_inputs(x.to(device), needs_upsample)
            logits = model(x)
            preds.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(y.numpy())
    infer_sec = time.perf_counter() - t0
    return {
        "acc": round(accuracy_score(targets, preds) * 100.0, 2),
        "prec": round(precision_score(targets, preds, average="macro", zero_division=0) * 100.0, 2),
        "rec": round(recall_score(targets, preds, average="macro", zero_division=0) * 100.0, 2),
        "f1": round(f1_score(targets, preds, average="macro", zero_division=0), 4),
        "infer_sec": round(infer_sec, 2),
    }


# 3. Eğitim & Resume Kaydı
results_csv = os.path.join(CFG["out_dir"], "step1_results.csv")
done_keys = set()
if os.path.exists(results_csv):
    prev_df = pd.read_csv(results_csv)
    for _, r in prev_df.iterrows():
        done_keys.add((str(r["model"]), int(r["seed"])))
    print(f"[RESUME] Mevcut {len(done_keys)} koşu bulundu, atlanacak.")

for seed in CFG["seeds"]:
    for model_name in CFG["models"]:
        if (model_name, seed) in done_keys:
            print(f"[ATLA] {model_name} | seed={seed} zaten kayıtlı.")
            continue

        set_seed(seed)
        train_loader = DataLoader(
            trainset, batch_size=CFG["batch_size"], shuffle=True, num_workers=CFG["num_workers"]
        )

        model, needs_upsample, mode = build_model(model_name)
        model = model.to(device)
        total_params = sum(p.numel() for p in model.parameters())

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-4)

        print(f"\n[EĞİTİM] model={model_name} ({mode}) | seed={seed} | params={total_params/1e6:.2f}M")
        t0 = time.perf_counter()
        loss_history = []

        for ep in range(1, CFG["epochs"] + 1):
            model.train()
            ep_loss = 0.0
            for x, y in train_loader:
                x, y = prep_inputs(x.to(device), needs_upsample), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                ep_loss += loss.item()
            avg_loss = ep_loss / len(train_loader)
            loss_history.append(round(avg_loss, 4))
            print(f"  Epoch {ep}/{CFG['epochs']} - loss: {avg_loss:.4f}")

        train_sec = round(time.perf_counter() - t0, 2)
        metrics = eval_model(model, test_loader, needs_upsample)

        ckpt_path = os.path.join(ckpt_dir, f"{model_name}_seed{seed}.pt")
        torch.save({
            "model_name": model_name,
            "seed": seed,
            "mode": mode,
            "needs_upsample": needs_upsample,
            "state_dict": model.state_dict(),
        }, ckpt_path)

        row = {
            "model": model_name,
            "mode": mode,
            "seed": seed,
            "epochs": CFG["epochs"],
            "params_M": round(total_params / 1e6, 3),
            "train_sec": train_sec,
            "loss_history": json.dumps(loss_history),
            "ckpt_path": ckpt_path,
            **metrics,
        }

        df_row = pd.DataFrame([row])
        write_header = not os.path.exists(results_csv)
        df_row.to_csv(results_csv, mode="a", header=write_header, index=False)
        print(f"  [TAMAM] acc={metrics['acc']}% | f1={metrics['f1']} | train={train_sec}s | ckpt kaydedildi.")

df_all = pd.read_csv(results_csv)
summary = df_all.groupby(["model", "mode"])[["params_M", "train_sec", "infer_sec", "acc", "f1"]].agg(["mean", "std"])
print("\n=== ADIM 1 ÖZET (MEAN ± STD) ===")
print(summary.to_string())
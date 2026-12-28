import json
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset

# ==============================================================================
# ADIM 6: ABLATION (ROBUST AUG AÇIK/KAPALI) & NİHAİ RAPOR ÖZETİ
# ==============================================================================
CFG6 = {
    "root_path": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\vize",
    "step1_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step1",
    "step2_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step2",
    "step3_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step3",
    "step5_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step5",
    "out_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step6",
    "run_ablation": True,      # Sadece birleştirme yapmak istersen False yap
    "ablation_seed": 42,
    "ablation_epochs": 5,
    "ablation_subset": 10000,  # Hızlı ablation için 10k alt-küme; tam veri için 50000 yapabilirsin
    "batch_size": 128,
    "lr": 5e-4,
    "num_workers": 0,
}

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

os.makedirs(CFG6["out_dir"], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def build_tf(robust: bool):
    ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if robust:
        ops.append(transforms.ColorJitter(0.2, 0.2, 0.2))
        ops.append(transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3))
    ops += [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    return transforms.Compose(ops)


def apply_corr(x_raw: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "clean":
        return x_raw
    if mode == "gaussian_noise":
        return torch.clamp(x_raw + 0.08 * torch.randn_like(x_raw), 0.0, 1.0)
    if mode == "blur":
        return transforms.functional.gaussian_blur(x_raw, kernel_size=[5, 5], sigma=[1.5, 1.5])
    if mode == "low_res":
        small = torch.nn.functional.interpolate(x_raw, size=(12, 12), mode="bilinear", align_corners=False)
        return torch.nn.functional.interpolate(small, size=(32, 32), mode="bilinear", align_corners=False)
    raise ValueError(mode)


if CFG6["run_ablation"]:
    testset_raw = torchvision.datasets.CIFAR10(
        root=CFG6["root_path"], train=False, download=False, transform=transforms.ToTensor()
    )
    raw_loader = DataLoader(testset_raw, batch_size=256, shuffle=False, num_workers=0)
    mean_t = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1).to(device)
    std_t = torch.tensor(CIFAR_STD).view(1, 3, 1, 1).to(device)

    ablation_rows = []
    for robust_flag in [False, True]:
        set_seed(CFG6["ablation_seed"])
        ds_full = torchvision.datasets.CIFAR10(
            root=CFG6["root_path"], train=True, download=False, transform=build_tf(robust_flag)
        )
        idx = np.random.choice(len(ds_full), size=min(CFG6["ablation_subset"], len(ds_full)), replace=False)
        loader = DataLoader(Subset(ds_full, idx), batch_size=CFG6["batch_size"], shuffle=True, num_workers=CFG6["num_workers"])

        model = BaselineCNN(10).to(device)
        opt = optim.AdamW(model.parameters(), lr=CFG6["lr"], weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()

        t0 = time.perf_counter()
        for ep in range(CFG6["ablation_epochs"]):
            model.train()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
        train_sec = round(time.perf_counter() - t0, 2)

        model.eval()
        scores = {}
        for mode in ["clean", "gaussian_noise", "blur", "low_res"]:
            preds, targets = [], []
            with torch.no_grad():
                for x_raw, y in raw_loader:
                    x_norm = (apply_corr(x_raw, mode).to(device) - mean_t) / std_t
                    preds.extend(model(x_norm).argmax(1).cpu().numpy())
                    targets.extend(y.numpy())
            scores[mode] = round(accuracy_score(targets, preds) * 100.0, 2)

        ablation_rows.append({
            "model": "BaselineCNN",
            "seed": CFG6["ablation_seed"],
            "subset_N": len(idx),
            "robust_aug": robust_flag,
            "train_sec": train_sec,
            **scores,
            "mean_corrupt_acc": round(np.mean([scores["gaussian_noise"], scores["blur"], scores["low_res"]]), 2),
        })
        print(f"[ABLATION] robust_aug={robust_flag} -> {scores}")

    df_ab = pd.DataFrame(ablation_rows)
    df_ab.to_csv(os.path.join(CFG6["out_dir"], "step6_ablation_baseline.csv"), index=False)

# Nihai özet birleştirme
df_s1 = pd.read_csv(os.path.join(CFG6["step1_dir"], "step1_results.csv"))
df_s3 = pd.read_csv(os.path.join(CFG6["step3_dir"], "step3_robustness_runs.csv"))

s1_agg = df_s1.groupby(["model", "mode"]).agg(
    params_M=("params_M", "mean"),
    train_sec_mean=("train_sec", "mean"),
    train_sec_std=("train_sec", "std"),
    infer_sec_mean=("infer_sec", "mean"),
    acc_mean=("acc", "mean"),
    acc_std=("acc", "std"),
    f1_mean=("f1", "mean"),
    f1_std=("f1", "std"),
).reset_index()

piv = df_s3.groupby(["model", "corruption"])["acc"].mean().unstack().reset_index()
piv["mean_corrupt_acc"] = piv[["gaussian_noise", "blur", "low_res"]].mean(axis=1)
piv["robustness_drop_pp"] = piv["clean"] - piv["mean_corrupt_acc"]

final_df = s1_agg.merge(piv, on="model", how="left").round(3)
final_csv = os.path.join(CFG6["out_dir"], "final_report_summary.csv")
final_md = os.path.join(CFG6["out_dir"], "final_report_summary.md")
final_df.to_csv(final_csv, index=False)

with open(final_md, "w", encoding="utf-8") as f:
    f.write("# Final Ödevi Özet Tablosu (3-Seed Ortalama)\n\n")
    f.write(final_df.to_markdown(index=False))
    f.write("\n")

print("\n=== ADIM 6 NİHAİ ÖZET ===")
print(final_df.to_string(index=False))
print(f"\n[TAMAM] Kaydedildi:\n  - {final_csv}\n  - {final_md}")
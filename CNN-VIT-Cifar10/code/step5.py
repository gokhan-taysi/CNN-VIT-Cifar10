import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# ADIM 5: PARAMETRE SAYISI, İŞLEM SÜRESİ VE DOĞRULUK ANALİZİ
# ==============================================================================
CFG5 = {
    "step1_csv": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step1\step1_results.csv",
    "step3_csv": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step3\step3_robustness_runs.csv",
    "out_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step5",
}

os.makedirs(CFG5["out_dir"], exist_ok=True)

df_s1 = pd.read_csv(CFG5["step1_csv"])
df_s3 = pd.read_csv(CFG5["step3_csv"])

# Bozulma ortalaması (seed ve model bazında)
df_corr = df_s3[df_s3["corruption"] != "clean"].groupby(["model", "seed"])["acc"].mean().reset_index(name="mean_corrupt_acc")
df_clean_s3 = df_s3[df_s3["corruption"] == "clean"][["model", "seed", "acc"]].rename(columns={"acc": "clean_acc_s3"})

merged = df_s1.merge(df_corr, on=["model", "seed"], how="left").merge(df_clean_s3, on=["model", "seed"], how="left")
merged["acc_per_100s_train"] = merged["acc"] / (merged["train_sec"] / 100.0 + 1e-8)
merged["robustness_drop_pp"] = merged["clean_acc_s3"] - merged["mean_corrupt_acc"]

summary = (
    merged.groupby(["model", "mode"])[
        ["params_M", "train_sec", "infer_sec", "acc", "mean_corrupt_acc", "robustness_drop_pp", "acc_per_100s_train"]
    ]
    .agg(["mean", "std"])
)
summary_path = os.path.join(CFG5["out_dir"], "step5_efficiency_summary.csv")
summary.to_csv(summary_path)

agg_mean = (
    merged.groupby(["model", "mode"])[
        ["params_M", "train_sec", "infer_sec", "acc", "mean_corrupt_acc", "robustness_drop_pp", "acc_per_100s_train"]
    ]
    .mean()
    .reset_index()
)

print("=== ADIM 5 VERİMLİLİK ÖZETİ (MEAN) ===")
print(agg_mean.to_string(index=False))

# 1. Parametre vs Doğruluk (kabarcık boyutu = eğitim süresi)
plt.figure(figsize=(8.5, 5.2))
for _, r in agg_mean.iterrows():
    size = max(120, r["train_sec"] * 0.35)
    plt.scatter(r["params_M"], r["acc"], s=size, alpha=0.75, edgecolors="black", linewidth=1.2)
    plt.annotate(
        f"{r['model']}\n({r['acc']:.1f}%, {r['train_sec']:.0f}s)",
        (r["params_M"], r["acc"]),
        textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9,
    )
plt.title("Parametre Sayısı, Eğitim Süresi ve Doğruluk İlişkisi")
plt.xlabel("Parametre Sayısı (M)")
plt.ylabel("Temiz Test Accuracy (%)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
p1 = os.path.join(CFG5["out_dir"], "tradeoff_params_acc.png")
plt.savefig(p1, dpi=200)
plt.close()

# 2. Eğitim Süresi vs Ortalama Bozulma Doğruluğu
plt.figure(figsize=(8.5, 5.2))
for _, r in agg_mean.iterrows():
    plt.scatter(r["train_sec"], r["mean_corrupt_acc"], s=220, alpha=0.8, edgecolors="black")
    plt.annotate(
        f"{r['model']} (drop: {r['robustness_drop_pp']:.1f} pp)",
        (r["train_sec"], r["mean_corrupt_acc"]),
        textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9,
    )
plt.title("Eğitim Süresi ve Bozulma Altında Ortalama Doğruluk")
plt.xlabel("Ortalama Eğitim Süresi (s)")
plt.ylabel("Ortalama Bozulma Accuracy (%)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
p2 = os.path.join(CFG5["out_dir"], "tradeoff_time_robustness.png")
plt.savefig(p2, dpi=200)
plt.close()

print(f"\n[TAMAM] Grafikler kaydedildi:\n  - {p1}\n  - {p2}\n  - {summary_path}")
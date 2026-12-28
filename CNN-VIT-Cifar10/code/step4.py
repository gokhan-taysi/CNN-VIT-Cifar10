import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

# ==============================================================================
# ADIM 4: GRAD-CAM (RESNET18) & ATTENTION GÖRSELLEŞTİRME (COMPACT VIT)
# ==============================================================================
CFG4 = {
    "root_path": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\vize",
    "step1_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step1",
    "out_dir": r"C:\Users\Gokhan\Desktop\Ortak_Drive\Okul\AİBÜ\Bolu_YL\2026-2027\2.Dönem\Makine_Ogrenmesi\final_outputs\step4",
    "seed": 42,
    "n_samples": 4,
}

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

os.makedirs(CFG4["out_dir"], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

testset_raw = torchvision.datasets.CIFAR10(
    root=CFG4["root_path"], train=False, download=False, transform=transforms.ToTensor()
)
classes = testset_raw.classes
mean_t = torch.tensor(CIFAR_MEAN).view(3, 1, 1).to(device)
std_t = torch.tensor(CIFAR_STD).view(3, 1, 1).to(device)


class CompactViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=192, depth=4, num_heads=3, mlp_ratio=2.0):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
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


def load_ckpt(model_name: str, seed: int):
    ckpt_path = os.path.join(CFG4["step1_dir"], "checkpoints", f"{model_name}_seed{seed}.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    if model_name == "ResNet18":
        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 10)
    elif model_name == "TinyViT":
        model = CompactViT(num_classes=10)
    else:
        raise ValueError(model_name)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, bool(ckpt.get("needs_upsample", False))


# 1. ResNet18 Grad-CAM
resnet, _ = load_ckpt("ResNet18", CFG4["seed"])
activations, gradients = [], []

def fwd_hook(_, __, output):
    activations.append(output.detach())

def bwd_hook(_, __, grad_output):
    gradients.append(grad_output[0].detach())

h_fwd = resnet.layer4[-1].register_forward_hook(fwd_hook)
h_bwd = resnet.layer4[-1].register_full_backward_hook(bwd_hook)

gradcam_maps, preds_res, labels_list, imgs_np = [], [], [], []
for i in range(CFG4["n_samples"]):
    activations.clear()
    gradients.clear()
    img_raw, label = testset_raw[i]
    x = ((img_raw.to(device) - mean_t) / std_t).unsqueeze(0).requires_grad_(True)
    logits = resnet(x)
    pred = logits.argmax(dim=1).item()
    resnet.zero_grad()
    logits[0, pred].backward()

    act = activations[0][0]
    grad = gradients[0][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * act).sum(dim=0))
    cam = cam / (cam.max() + 1e-8)
    cam_up = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0), size=(32, 32), mode="bilinear", align_corners=False
    ).squeeze().cpu().numpy()

    gradcam_maps.append(cam_up)
    preds_res.append(pred)
    labels_list.append(label)
    imgs_np.append(img_raw.permute(1, 2, 0).numpy())

h_fwd.remove()
h_bwd.remove()

# 2. CompactViT Attention Rollout / Last-Layer CLS Attention
vit, needs_upsample = load_ckpt("TinyViT", CFG4["seed"])
attn_storage = []

def attn_hook(module, input, output):
    # MultiheadAttention forward döndürürken need_weights=True için ayrı çağrı yapacağız
    pass

attn_maps, preds_vit = [], []
last_layer = vit.encoder.layers[-1]
grid_h = vit.img_size // vit.patch_size
grid_w = vit.img_size // vit.patch_size

for i in range(CFG4["n_samples"]):
    img_raw, _ = testset_raw[i]
    x = ((img_raw.to(device) - mean_t) / std_t).unsqueeze(0)
    if needs_upsample:
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

    with torch.no_grad():
        logits = vit(x)
        pred_v = logits.argmax(dim=1).item()
        preds_vit.append(pred_v)

        # Ara katmanları geçirip son bloğun self_attn ağırlığını al
        B = x.size(0)
        tokens = vit.proj(x).flatten(2).transpose(1, 2)
        h = torch.cat((vit.cls_token.expand(B, -1, -1), tokens), dim=1) + vit.pos_embed
        for layer in vit.encoder.layers[:-1]:
            h = layer(h)
        h_norm = last_layer.norm1(h)
        _, attn_weights = last_layer.self_attn(
            h_norm, h_norm, h_norm, need_weights=True, average_attn_weights=True
        )
        # CLS token (index 0) -> patch tokenleri (1:)
        cls_attn = attn_weights[0, 0, 1:].reshape(grid_h, grid_w)
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
        attn_up = F.interpolate(
            cls_attn.unsqueeze(0).unsqueeze(0), size=(32, 32), mode="bilinear", align_corners=False
        ).squeeze().cpu().numpy()
        attn_maps.append(attn_up)

# 3. Kaydetme
fig, axes = plt.subplots(CFG4["n_samples"], 3, figsize=(10.5, 3.2 * CFG4["n_samples"]))
for i in range(CFG4["n_samples"]):
    axes[i, 0].imshow(imgs_np[i])
    axes[i, 0].set_title(f"Orijinal ({classes[labels_list[i]]})")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(imgs_np[i])
    axes[i, 1].imshow(gradcam_maps[i], cmap="jet", alpha=0.45)
    axes[i, 1].set_title(f"ResNet18 Grad-CAM ({classes[preds_res[i]]})")
    axes[i, 1].axis("off")

    axes[i, 2].imshow(imgs_np[i])
    axes[i, 2].imshow(attn_maps[i], cmap="inferno", alpha=0.55)
    axes[i, 2].set_title(f"CompactViT Attn ({classes[preds_vit[i]]})")
    axes[i, 2].axis("off")

plt.tight_layout()
out_fig = os.path.join(CFG4["out_dir"], "interpretability_comparison.png")
plt.savefig(out_fig, dpi=200)
plt.close()
print(f"[TAMAM] Adım 4 görseli kaydedildi: {out_fig}")
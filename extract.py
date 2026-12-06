"""Last-layer DINOv2 patch tokens, before and after the final LayerNorm,
for 5 ImageNet validation images per class. Run once on a Colab GPU.
Needs the ILSVRC/imagenet-1k terms accepted on Hugging Face and huggingface_hub.login().
"""
import os

import numpy as np
import torch
from datasets import load_dataset
from torchvision import transforms

PER_CLASS = 5
N = 1000 * PER_CLASS
BATCH = 100

model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg").cuda().eval()
prep = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

os.makedirs("tokens", exist_ok=True)
pre = np.lib.format.open_memmap("tokens/prenorm.npy", "w+", np.float16, (N, 256, 768))
post = np.lib.format.open_memmap("tokens/postnorm.npy", "w+", np.float16, (N, 256, 768))


def run(batch, i):
    with torch.no_grad():
        out = model.forward_features(torch.stack(batch).cuda())
    # x_prenorm is [CLS, 4 registers, 256 patches]
    pre[i:i + len(batch)] = out["x_prenorm"][:, 5:].cpu().numpy()
    post[i:i + len(batch)] = out["x_norm_patchtokens"].cpu().numpy()
    if i == 0:
        assert torch.allclose(model.norm(out["x_prenorm"])[:, 5:], out["x_norm_patchtokens"], atol=1e-4)


count = np.zeros(1000, dtype=int)
labels, batch = [], []
for ex in load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True):
    if count[ex["label"]] == PER_CLASS:
        continue
    count[ex["label"]] += 1
    labels.append(ex["label"])
    batch.append(prep(ex["image"].convert("RGB")))
    if len(batch) == BATCH:
        run(batch, len(labels) - BATCH)
        batch = []
        print(len(labels), "/", N)
    if len(labels) == N:
        break

assert len(labels) == N
pre.flush()
post.flush()
np.save("tokens/labels.npy", np.array(labels))
np.save("tokens/ln_gamma.npy", model.norm.weight.detach().cpu().numpy())
np.save("tokens/ln_beta.npy", model.norm.bias.detach().cpu().numpy())

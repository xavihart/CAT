"""Measure latent-std ratio stock/tuned for a fine-tuned SD-VAE (rescale factor r).
Usage: python measure_rescale.py <env> <ckpt_path>   -> prints 'RESCALE <r>' as the last line.
"""
import os, sys
import torch

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model"))
os.environ.setdefault("ACWM_DATA_ROOT", os.path.join(PROJ, "data"))
from acwm.dataset.dataset import RoboticsDatasetWrapper
from diffusers import AutoencoderKL

env, ckpt = sys.argv[1], sys.argv[2]
dev = "cuda"
SCALE = 0.18215
ds = RoboticsDatasetWrapper.get_dataset(env, split="ind_train", max_trajs=100, seq_len=1)
frames = torch.stack([ds[i]["obs"][0] for i in range(0, len(ds), max(1, len(ds) // 256))])[:256]


def std_of(vae):
    outs = []
    with torch.no_grad():
        for i in range(0, frames.shape[0], 32):
            z = vae.encode(frames[i:i + 32].to(dev) * 2 - 1).latent_dist.mean * SCALE
            outs.append(z.cpu())
    return torch.cat(outs).std().item()


vae = AutoencoderKL.from_pretrained(os.environ.get("SDVAE_PATH", "stabilityai/sd-vae-ft-mse")).to(dev).eval()
s0 = std_of(vae)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
vae.load_state_dict(ck["vae"]); vae.to(dev).eval()
s1 = std_of(vae)
print(f"stock_std {s0:.4f} tuned_std {s1:.4f}")
print(f"RESCALE {s0 / s1:.3f}")

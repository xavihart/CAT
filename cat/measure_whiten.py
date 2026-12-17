"""Whitening control: a per-arm affine latent map z' = W (z - mu), W = s_stock * Sigma^{-1/2} (ZCA over
the 4 channels, pooled over positions), so the WM sees isotropic, decorrelated channels at the stock
overall scale. Isolates "better-conditioned latents" from "control-aware latents".
Usage: python measure_whiten.py <env> <ckpt|stock> <out.json>   -> prints 'WHITEN <out.json>' last.
The json ({"mu","W","Winv","target_std"}) is accepted wherever a float rescale is (sd_vae.py,
extract_sdvae.py --rescale).
"""
import os, sys, json
import numpy as np
import torch

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model"))
os.environ.setdefault("ACWM_DATA_ROOT", os.path.join(PROJ, "data"))
from acwm.dataset.dataset import RoboticsDatasetWrapper
from diffusers import AutoencoderKL

env, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
dev = "cuda"
SCALE = 0.18215
if env == "rt1":                                                      # 256 random train frames, fixed seed
    import rt1_data
    np.random.seed(0)
    ds = rt1_data.RT1Clips("train", seq_len=1)
    frames = torch.stack([ds[i]["obs"][0] for i in range(256)])
else:
    ds = RoboticsDatasetWrapper.get_dataset(env, split="ind_train", max_trajs=100, seq_len=1)
    frames = torch.stack([ds[i]["obs"][0] for i in range(0, len(ds), max(1, len(ds) // 256))])[:256]


def latents(vae):
    outs = []
    with torch.no_grad():
        for i in range(0, frames.shape[0], 32):
            outs.append((vae.encode(frames[i:i + 32].to(dev) * 2 - 1).latent_dist.mean * SCALE).cpu())
    return torch.cat(outs).double()                                   # [N,C,h,w]


vae = AutoencoderKL.from_pretrained(os.environ.get("SDVAE_PATH", "stabilityai/sd-vae-ft-mse")).to(dev).eval()
SCALE = vae.config.scaling_factor                                     # 0.18215 for SD-VAE, 0.2614 for the 16-ch KL-f8
z = latents(vae)
target = z.std().item()                                               # stock overall scale
if ckpt != "stock":
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    vae.load_state_dict(ck["vae"]); vae.to(dev).eval()
    z = latents(vae)
zc = z.permute(1, 0, 2, 3).flatten(1)                                 # [C, N*h*w]
mu = zc.mean(1)
cov = torch.cov(zc)
ev, V = (torch.from_numpy(x) for x in np.linalg.eigh(cov.numpy()))  # some torch builds lack CPU LAPACK
W = target * V @ torch.diag(ev.clamp(min=1e-12) ** -0.5) @ V.T
Winv = V @ torch.diag(ev.clamp(min=1e-12) ** 0.5) @ V.T / target
json.dump({"mu": mu.tolist(), "W": W.tolist(), "Winv": Winv.tolist(), "target_std": target,
           "chan_eig": ev.tolist()}, open(out, "w"), indent=1)
print(f"target_std {target:.4f} chan_eig {[round(e, 5) for e in ev.tolist()]}")
print(f"WHITEN {out}")

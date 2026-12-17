"""SD-VAE (Stable Diffusion AutoencoderKL) wrapper, per-frame (no temporal compression).
Matches the WanVAEWrapper interface: encode([B,T,3,H,W] in [-1,1]) -> [B,T,4,H/8,W/8];
decode_to_pixel([B,T,4,h,w]) -> [B,T,3,H,W] in [-1,1]. Each frame -> one latent (T_latent==T).
"""
import os
import torch
import torch.nn as nn
from diffusers import AutoencoderKL

SCALE = 0.18215


class SDVAEWrapper(nn.Module):
    def __init__(self, pretrained_path: str = None, latent_rescale: float = 1.0):
        super().__init__()
        # pretrained_path may be an HF repo id OR a local fine-tuned .pt (with a 'vae' state_dict,
        # e.g. runs/tok/best.pt) -> load stock arch then the tuned weights.
        stock = os.environ.get("SDVAE_PATH", "stabilityai/sd-vae-ft-mse")
        pretrained_path = os.path.expandvars(pretrained_path) if pretrained_path else stock
        if str(pretrained_path).endswith(".pt"):
            import torch as _t
            self.model = AutoencoderKL.from_pretrained(stock)
            ck = _t.load(pretrained_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["vae"] if "vae" in ck else ck)
        else:
            self.model = AutoencoderKL.from_pretrained(pretrained_path)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.scale = SCALE
        # latent_rescale r: encode multiplies by r, decode divides — lets shrunken-scale fine-tuned
        # latents be re-standardized for the diffusion WM without touching the VAE weights.
        # latent_rescale may instead be a whitening json (cat/measure_whiten.py): z' = W (z - mu).
        self.affine = None
        if isinstance(latent_rescale, str) and latent_rescale.endswith(".json"):
            import json
            a = json.load(open(os.path.expandvars(latent_rescale)))
            self.affine = {k: torch.tensor(a[k], dtype=torch.float32) for k in ("mu", "W", "Winv")}
            latent_rescale = 1.0
        self.latent_rescale = float(latent_rescale)

    def _whiten(self, lat, inverse=False):
        a = {k: v.to(lat.device, lat.dtype) for k, v in self.affine.items()}
        if inverse:
            return torch.einsum("ij,njhw->nihw", a["Winv"], lat) + a["mu"].view(1, -1, 1, 1)
        return torch.einsum("ij,njhw->nihw", a["W"], lat - a["mu"].view(1, -1, 1, 1))

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 3, H, W] in [-1, 1] -> [B, T, 4, H/8, W/8]
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        lat = self.model.encode(xf).latent_dist.mean * self.scale * self.latent_rescale
        if self.affine is not None:
            lat = self._whiten(lat)
        return lat.reshape(B, T, lat.shape[1], lat.shape[2], lat.shape[3])

    @torch.no_grad()
    def decode_to_pixel(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: [B, T, 4, h, w] -> [B, T, 3, H, W] in [0, 1]
        B, T, C, h, w = latent.shape
        z = latent.reshape(B * T, C, h, w)
        if self.affine is not None:
            z = self._whiten(z, inverse=True)
        z = z / (self.scale * self.latent_rescale)
        img = self.model.decode(z).sample            # [-1, 1]
        img = img.clamp(-1, 1)      # interface contract: [-1,1] (callers apply (x+1)/2);
                                    # was [0,1] -> double-scaled to [0.5,1] downstream (wash-out bug)
        return img.reshape(B, T, 3, img.shape[2], img.shape[3])

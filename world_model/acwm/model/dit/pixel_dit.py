"""Pixel-space video DiT.

This is the *pixel* variant of `acwm.model.dit.dit.DiT`. Instead of operating on a
Wan-VAE latent, it operates directly on RGB pixel frames. The spatial downsampling that
the Wan-VAE used to perform is folded into the DiT's own patchify module: the patchify
`Conv2d(kernel=stride=patch_size)` turns each [3, H, W] frame into a (H/patch) x (W/patch)
grid of `dim`-tokens. The temporal dimension is kept unchanged (no temporal compression),
so the model is a plain pixel video diffusion transformer.

Concretely, for 240x240 push_cube frames with `patch_size=16` we get a 15x15 spatial token
grid per frame -- the same token-grid the original model had after Wan-VAE (H/8 -> 30x30)
plus its internal `patch_size=2` (-> 15x15). The transformer blocks are reused verbatim
from `DiT`; only the input/output channel count (3) and the patch size differ.

We do NOT modify `dit.py` -- this file only subclasses it.
"""

from acwm.model.dit.dit import DiT  # building blocks reused unchanged


class PixelVideoDiT(DiT):
    """DiT that consumes/produces RGB pixel video.

    Args mirror `DiT`, with pixel-appropriate defaults:
        in_channels=3   (RGB; the diffusion variable is the pixel frame itself)
        patch_size=16   (spatial downsample folded into patchify; 240/16 = 15 tokens)

    Everything else (spatial+temporal factorized attention, AdaLN / cross-attn action
    conditioning, RoPE, final layer, (un)patchify) is inherited from `DiT`. The forward
    signature is identical: forward(x, t, action) with x of shape [B, T, H, W, 3].
    """

    def __init__(self, in_channels: int = 3, patch_size: int = 16, **kwargs):
        assert in_channels == 3, (
            f"PixelVideoDiT operates directly on RGB pixels; expected in_channels=3, "
            f"got {in_channels}."
        )
        super().__init__(in_channels=in_channels, patch_size=patch_size, **kwargs)

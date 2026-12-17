"""ACWM-DDT: Decoupled Video DiT (arXiv 2504.05741, code github.com/MCG-NJU/DDT).

Splits the single denoiser into two networks with a new action-injection scheme:
    encoder f1:  z   = f1(o1, a_1:t, noisy_2:t, t)   # action injected HERE only (AdaLN c=t+a)
    decoder f2:  x0  = f2(noisy_2:t, z, t)           # conditioned on z (+ timestep) via AdaLN-Zero
                                                      # the decoder is ACTION-FREE

The decoder's token stream is the patchified noisy input (same as the encoder's), and the
encoder's final hidden state z is the per-token "self-condition" that modulates every decoder
block through AdaLN (replacing the timestep/action signal a normal DiT block would use).

Param parity with the baseline DiT: a decoder block injects z through the SAME
`adaLN_modulation` Linear(dim, 6*dim) a normal block uses for its (t+a) conditioning, and we add
NO fusion/projection. So with `num_encoder_layers + num_decoder_layers == baseline num_layers`
(and same dim), total params match DiT-S (~216M) — exactly how DDT compares to its baselines.

Everything is reused from `acwm/model/dit/dit.py` (not modified): patchify/unpatchify,
timestep embedding, get_cond, ActionEmbedder, FinalLayer, Attention, and the encoder Blocks.
"""

import einops
import torch
from torch import nn

from acwm.model.dit.dit import DiT, DiTBlock, AttentionType, RotaryType


class DecoderDiTBlock(DiTBlock):
    """Same as DiTBlock, but its AdaLN consumes a PER-TOKEN conditioning [B,T,h,w,dim]
    (the spatial self-condition z) instead of a broadcast [B,T,dim] vector."""

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x:    [B, T, h, w, dim]
        # cond: [B, T, h, w, dim]  (per-token; already spatial -> no broadcast)
        m = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x = x + self.attn(self.norm1(x) * (1 + m[1]) + m[0]) * m[2]
        x = x + self.ffwd(self.norm2(x) * (1 + m[4]) + m[3]) * m[5]
        return x


class DecoderBlock(nn.Module):
    """Spatial + temporal DecoderDiTBlock (mirrors dit.Block); action-free (no cross-attn)."""

    def __init__(self, dim, num_heads, rope_config=None, temporal_causal=True, use_flash_attn=True):
        super().__init__()
        self.s_block = DecoderDiTBlock(
            dim, num_heads, is_causal=False, attention_type=AttentionType.SPATIAL,
            rotary_type=rope_config[AttentionType.SPATIAL] if rope_config else RotaryType.STANDARD,
            use_flash_attn=use_flash_attn,
        )
        self.t_block = DecoderDiTBlock(
            dim, num_heads, is_causal=temporal_causal, attention_type=AttentionType.TEMPORAL,
            rotary_type=rope_config[AttentionType.TEMPORAL] if rope_config else RotaryType.STANDARD,
            use_flash_attn=use_flash_attn,
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.s_block(x, cond)
        x = self.t_block(x, cond)
        return x


class DecoupledVideoDiT(DiT):
    """Decoupled DiT. Inherited `self.blocks` is the ENCODER (f1); a separate
    `self.decoder_blocks` is the DECODER (f2). Same forward signature/output as DiT, so it is a
    drop-in backbone for either the latent pipeline (DiffusionForcing_WM, in_channels=16,
    patch_size=2) or the pixel pipeline (PixelVideoDiffusion_WM, in_channels=3, patch_size=16).
    """

    def __init__(
        self,
        in_channels: int = 16,
        patch_size: int = 2,
        dim: int = 768,
        num_encoder_layers: int = 7,
        num_decoder_layers: int = 3,
        num_heads: int = 12,
        action_dim: int = 0,
        action_compress_rate: int = 4,
        max_frames: int = 16,
        rope_config=None,
        action_dropout_prob: float = 0.0,
        temporal_causal: bool = True,
        use_flash_attn: bool = True,
        action_conditioning: str = "adaLN",
        decoder_use_timestep: bool = True,
    ) -> None:
        # Parent builds the ENCODER as self.blocks (num_layers = num_encoder_layers) and all the
        # shared modules (x_proj, timestep_mlp, action_embedder, final_layer) + initialize_weights.
        super().__init__(
            in_channels=in_channels, patch_size=patch_size, dim=dim,
            num_layers=num_encoder_layers, num_heads=num_heads, action_dim=action_dim,
            action_compress_rate=action_compress_rate, max_frames=max_frames,
            rope_config=rope_config, action_dropout_prob=action_dropout_prob,
            temporal_causal=temporal_causal, use_flash_attn=use_flash_attn,
            action_conditioning=action_conditioning,
        )
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.decoder_use_timestep = decoder_use_timestep

        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(dim, num_heads, rope_config=rope_config,
                         temporal_causal=temporal_causal, use_flash_attn=use_flash_attn)
            for _ in range(num_decoder_layers)
        ])

        # Decoder blocks were created after parent.initialize_weights(), so init them the same way:
        # xavier on Linears, then AdaLN-Zero (zero the last adaLN Linear).
        for module in self.decoder_blocks.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for blk in self.decoder_blocks:
            for sub in (blk.s_block, blk.t_block):
                nn.init.constant_(sub.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(sub.adaLN_modulation[-1].bias, 0)

    def _timestep_cond(self, t: torch.Tensor) -> torch.Tensor:
        """Timestep-only conditioning [B, T, dim] (no action) for the decoder + final layer."""
        B, T = t.shape
        t_flat = einops.rearrange(t, "b t -> (b t)")
        emb = self.timestep_mlp(self.timestep_embedding(t_flat))
        return einops.rearrange(emb, "(b t) d -> b t d", t=T)

    def forward(self, x: torch.Tensor, t: torch.Tensor, action: torch.Tensor,
                return_features: bool = False):
        B, T, H, W, C = x.shape
        x0 = self.patchify(x)                                  # [B,T,h,w,dim]

        # ── encoder f1: action injected via AdaLN (c = t_emb + a_emb) ──────────
        c, action_tokens = self.get_cond(t, action)
        h = x0
        for blk in self.blocks:
            h = blk(h, c, action_tokens=action_tokens)
        z = h                                                  # self-condition [B,T,h,w,dim]

        # ── decoder f2: action-free, conditioned on z (+ per-frame timestep) ──
        t_cond = self._timestep_cond(t)                        # [B,T,dim]
        if self.decoder_use_timestep:
            cond = z + t_cond[:, :, None, None, :]             # per-token z + broadcast timestep
        else:
            cond = z
        d = x0
        for blk in self.decoder_blocks:
            d = blk(d, cond)

        out = self.final_layer(d, t_cond)                      # timestep-only -> decoder stays action-free
        out = einops.rearrange(out, "b t h w d -> (b t) h w d")
        out = self.unpatchify(out)
        out = einops.rearrange(out, "(b t) h w c -> b t h w c", t=T)
        if return_features:
            return out, z                                      # z = encoder self-condition [B,T,h,w,dim]
        return out

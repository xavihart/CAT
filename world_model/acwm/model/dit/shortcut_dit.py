"""ShortcutDiT: causal video DiT with shortcut conditioning (noise level sigma + step size d).

For the autoregressive shortcut-forcing world model (Dreamer4, arXiv 2509.24527; shortcut models,
Frans et al.). Identical to DiT except the per-frame conditioning is built from BOTH the signal
level sigma AND the step size d (two sinusoidal embeddings), then summed with the action embedding
(AdaLN). The network output is interpreted as the flow VELOCITY (velocity-prediction).

Reuses everything else from dit.py (patchify/unpatchify, blocks, final_layer, causal temporal
attention via temporal_causal=True). Does not modify dit.py.
"""

import einops
import torch
from torch import nn

from acwm.model.dit.dit import DiT


class ShortcutDiT(DiT):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dim = self.timestep_mlp[0].out_features
        # step-size embedder, mirrors timestep_mlp (consumes sinusoidal embedding of d)
        self.step_embedder = nn.Sequential(
            nn.Linear(256, dim, bias=True),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=True),
        )
        nn.init.normal_(self.step_embedder[0].weight, std=0.02)
        nn.init.normal_(self.step_embedder[2].weight, std=0.02)
        nn.init.constant_(self.step_embedder[0].bias, 0)
        nn.init.constant_(self.step_embedder[2].bias, 0)

    def get_cond(self, sigma_t: torch.Tensor, d: torch.Tensor, action: torch.Tensor):
        # sigma_t, d: [B, T] in [0,1].  Scale to the timestep-embedding range (~[0,1000]).
        B, T = sigma_t.shape
        sig_flat = einops.rearrange(sigma_t * 1000.0, "b t -> (b t)")
        d_flat = einops.rearrange(d * 1000.0, "b t -> (b t)")

        sig_emb = self.timestep_mlp(self.timestep_embedding(sig_flat))   # [(B T), dim]
        step_emb = self.step_embedder(self.timestep_embedding(d_flat))   # [(B T), dim]
        c = einops.rearrange(sig_emb + step_emb, "(b t) d -> b t d", t=T)

        if self.training and self.action_dropout_prob > 0:
            should_drop = torch.rand((B, 1, 1), device=action.device) < self.action_dropout_prob
            action = torch.where(should_drop, self.get_null_cond(action), action)

        action_emb = self.action_embedder(action)                       # [B, T, dim]
        if self.action_conditioning == "adaLN":
            return c + action_emb, None
        else:  # cross_attn
            return c, action_emb

    def forward(self, x: torch.Tensor, sigma_t: torch.Tensor, d: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        B, T, H, W, C = x.shape
        x = self.patchify(x)
        c, action_tokens = self.get_cond(sigma_t, d, action)
        for block in self.blocks:
            x = block(x, c, action_tokens=action_tokens)
        x = self.final_layer(x, c)
        x = einops.rearrange(x, "b t h w d -> (b t) h w d")
        x = self.unpatchify(x)
        x = einops.rearrange(x, "(b t) h w c -> b t h w c", t=T)
        return x                                                        # velocity prediction

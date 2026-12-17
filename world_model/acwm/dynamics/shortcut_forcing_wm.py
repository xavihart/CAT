"""ShortcutForcing_WM: autoregressive latent video world model trained with shortcut forcing.

Velocity-prediction shortcut models (Frans et al.) + diffusion forcing (per-frame noise, causal)
= "shortcut forcing" (Dreamer4, arXiv 2509.24527). Mirrors dreamer4/dreamer4/train_dynamics.py,
in velocity form. Latent space (Wan-VAE), causal DiT (ShortcutDiT) conditioned on (sigma, d).

Convention: sigma in [0,1] is the SIGNAL level (sigma=1 clean, sigma=0 noise).
  z_tilde = (1-sigma) * z0 + sigma * z1     (z0=noise, z1=clean)
  true velocity toward clean: v = z1 - z0
  model outputs b_hat ~ v ; Euler step advances sigma by d: z <- z + b_hat * d.
"""

import math
import torch
from torch import nn

from acwm.model.dit.shortcut_dit import ShortcutDiT
from acwm.model.interface import VAE_CLASS_MAP


class ShortcutForcing_WM(nn.Module):
    def __init__(self, model_name, model_config):
        super().__init__()
        self.model_name = model_name
        self.model_config = model_config

        dit_keys = [
            'in_channels', 'patch_size', 'dim', 'num_layers', 'num_heads',
            'action_dim', 'action_compress_rate', 'max_frames',
            'rope_config', 'action_dropout_prob', 'temporal_causal',
            'use_flash_attn', 'action_conditioning',
        ]
        dit_config = {k: v for k, v in model_config.items() if k in dit_keys}
        dit_config.setdefault('in_channels', 16)
        dit_config.setdefault('patch_size', 2)
        dit_config.setdefault('action_compress_rate', 4)
        dit_config['temporal_causal'] = True            # AR => causal temporal attention

        self.model = ShortcutDiT(**dit_config)
        self.vae = VAE_CLASS_MAP[model_config['vae_name']](*model_config.get('vae_config', []))

        # shortcut-forcing hyperparameters
        self.k_max = int(model_config.get('k_max', 8))
        self.emax = int(round(math.log2(self.k_max)))
        self.self_fraction = float(model_config.get('self_fraction', 0.25))
        self.bootstrap_start = int(model_config.get('bootstrap_start', 5000))
        self.eval_d = float(model_config.get('eval_d', 0.25))
        self.temporal_compress_rate = int(model_config.get('temporal_compress_rate', 4))

        # global-ish step counter (buffer => saved/restored across --resume)
        self.register_buffer('train_step', torch.zeros(1, dtype=torch.long), persistent=True)
        self.last_flow = None
        self.last_boot = None

    # ── Wan-VAE encode (same as DiffusionForcing_WM) ───────────────────────────
    def encode_obs(self, o):
        with torch.no_grad():
            o = o * 2.0 - 1.0
            if o.shape[-1] == 3:
                o = o.permute(0, 1, 4, 2, 3).contiguous()
            latent = self.vae.encode(o)                 # [B, T_lat, 16, H/8, W/8]
            latent = latent.permute(0, 1, 3, 4, 2).contiguous()  # [B, T_lat, h, w, 16]
        return latent

    # ── shortcut-forcing training loss (velocity form) ─────────────────────────
    def training_loss(self, z, a, obs=None):
        # z = clean latent z1: [B, T, h, w, 16];  a: [B, T_pix, A]
        device = z.device
        B, T = z.shape[0], z.shape[1]
        z1 = z
        if self.training:
            self.train_step += 1
        cur_step = int(self.train_step.item())

        kmax, emax = self.k_max, self.emax
        B_self = min(int(round(self.self_fraction * B)), B)
        B_emp = B - B_self

        # step size per (row, frame): empirical rows finest (d=1/kmax), self rows coarser
        step_idx_emp = torch.full((B_emp, T), emax, device=device, dtype=torch.long)
        if B_self > 0:
            step_idx_self = torch.randint(0, max(1, emax), (B_self, T), device=device)
            step_idx = torch.cat([step_idx_emp, step_idx_self], dim=0)
        else:
            step_idx = step_idx_emp
        d_all = 1.0 / (2.0 ** step_idx.float())          # [B, T]

        # sigma per (row, frame): K = 2^step_idx, j ~ U[0,K), sigma = j/K
        K = (2 ** step_idx).float()
        j = torch.floor(torch.rand((B, T), device=device) * K)
        sigma = j / K                                    # [B, T] in [0,1)

        z0 = torch.randn_like(z1)
        s = sigma.view(B, T, 1, 1, 1)
        z_tilde = (1.0 - s) * z0 + s * z1
        v_true = z1 - z0
        w = 0.9 * sigma + 0.1                            # [B, T]

        b_hat = self.model(z_tilde, sigma, d_all, a)     # velocity prediction [B,T,h,w,16]

        # empirical flow loss
        if B_emp > 0:
            flow_per = ((b_hat[:B_emp] - v_true[:B_emp]) ** 2).mean(dim=(2, 3, 4))   # [B_emp,T]
            loss_emp = (w[:B_emp] * flow_per).mean()
            self.last_flow = flow_per.mean().detach()
        else:
            loss_emp = torch.zeros((), device=device)

        # self-consistency (bootstrap) loss
        loss_self = torch.zeros((), device=device)
        do_boot = (B_self > 0) and (cur_step >= self.bootstrap_start)
        if do_boot:
            sl = slice(B_emp, B)
            z_t_s, sig_s, d_s, a_s = z_tilde[sl], sigma[sl], d_all[sl], a[sl]
            d_half = d_s / 2.0
            with torch.no_grad():
                b1 = self.model(z_t_s, sig_s, d_half, a_s)
                z_prime = z_t_s + b1 * d_half.view(B_self, T, 1, 1, 1)
                b2 = self.model(z_prime, (sig_s + d_half).clamp(max=1.0), d_half, a_s)
                vbar = (b1 + b2) / 2.0                    # detached (no_grad)
            b_d = b_hat[sl]
            boot_per = ((b_d - vbar) ** 2).mean(dim=(2, 3, 4))                       # [B_self,T]
            loss_self = (w[sl] * boot_per).mean()
            self.last_boot = boot_per.mean().detach()

        loss = (loss_emp * B_emp + loss_self * B_self) / B
        return loss

    # ── few-step causal autoregressive rollout ─────────────────────────────────
    def generate(self, o_0, a, num_inference_steps=None, noise_level=0.0, mode="ar", eval_d=None):
        # o_0: [B,H,W,3] in [0,1]; a: [B,T_pix,A]; returns [B,T_pix,H,W,3] in [0,1]
        B = o_0.shape[0]
        T_pixel = a.shape[1]
        device = o_0.device

        z_0 = self.encode_obs(o_0.unsqueeze(1))          # [B,1,h,w,16]
        tcr = self.temporal_compress_rate
        T_lat = (T_pixel - 1) // tcr + 1 if tcr > 1 else T_pixel
        h, w, D = z_0.shape[2], z_0.shape[3], z_0.shape[4]

        d = float(eval_d) if eval_d is not None else self.eval_d
        K = int(round(1.0 / d))
        d = 1.0 / K
        d_min = 1.0 / self.k_max

        z_all = z_0.clone()                              # clean history [B,1,h,w,16]
        for jf in range(1, T_lat):
            t_len = jf + 1
            z = torch.randn(B, 1, h, w, D, device=device)         # sigma=0 (noise)
            L_curr = self.model.action_compress_rate * jf + 1
            a_curr = a[:, :L_curr]
            for i in range(K):
                sigma_i = i / K
                seq = torch.cat([z_all, z], dim=1)                # [B,t_len,h,w,16]
                sigma_seq = torch.ones(B, t_len, device=device)   # history clean
                sigma_seq[:, -1] = sigma_i
                d_seq = torch.full((B, t_len), d_min, device=device)
                d_seq[:, -1] = d
                with torch.no_grad():
                    b = self.model(seq, sigma_seq, d_seq, a_curr)
                    z = z + b[:, -1:] * d                          # Euler: sigma += d
            z_all = torch.cat([z_all, z], dim=1)                   # append clean frame

        with torch.no_grad():
            z_for_vae = z_all.permute(0, 1, 4, 2, 3).contiguous()
            video = self.vae.decode_to_pixel(z_for_vae)
            video = ((video + 1.0) / 2.0).permute(0, 1, 3, 4, 2).contiguous().clamp(0, 1)
        return video

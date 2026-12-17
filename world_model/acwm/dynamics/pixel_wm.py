"""Pixel-space diffusion-forcing world model (VAE-free).

Drop-in sibling of `acwm.dynamics.diffusion_forcing_wm.DiffusionForcing_WM`, but with the
Wan-VAE removed. The "latent" the diffusion runs on is simply the RGB pixel video, scaled
to [-1, 1]. Spatial downsampling is handled entirely inside `PixelVideoDiT.patchify`, and
the temporal dimension is preserved (no 4x temporal compression), so `action_compress_rate`
defaults to 1 (one action token per frame) and `temporal_compress_rate` is 1.

Exposes the same interface the trainer/evaluator use:
    encode_obs(o)             -> pixel "latent"  [B, T, H, W, 3] in [-1, 1]
    training_loss(z, a)       -> scalar flow-matching loss
    generate(o_0, a, ...)     -> predicted video [B, T, H, W, 3] in [0, 1]

This file does not modify any existing model files; it imports the DiT building blocks
and the flow-matching scheduler directly.
"""

import torch
from torch import nn
from tqdm import tqdm

from acwm.model.dit.pixel_dit import PixelVideoDiT
from acwm.model.diffusion.flow_matching import FlowMatchScheduler


class PixelVideoDiffusion_WM(nn.Module):
    def __init__(self, model_name, model_config):
        super().__init__()
        self.model_name = model_name
        self.model_config = model_config

        # DiT-specific keys (same set as DiffusionForcing_WM, no VAE keys).
        dit_keys = [
            'in_channels', 'patch_size', 'dim', 'num_layers', 'num_heads',
            'action_dim', 'action_compress_rate', 'max_frames',
            'rope_config', 'action_dropout_prob', 'temporal_causal',
            'use_flash_attn', 'action_conditioning',
        ]
        dit_config = {k: v for k, v in model_config.items() if k in dit_keys}

        # Pixel-space defaults: RGB in/out, large patch for spatial downsample,
        # no temporal compression of the action stream.
        dit_config.setdefault('in_channels', 3)
        dit_config.setdefault('patch_size', 16)
        dit_config.setdefault('action_compress_rate', 1)

        # Diffusion Forcing -> causal temporal attention (matches the baseline wrapper).
        dit_config['temporal_causal'] = True

        # Backbone select: 'pixel' (default, single DiT) or 'decoupled' (ACWM-DDT encoder/decoder).
        # Both share the SAME x0/JiT training+sampling below, so swapping backbone is a clean A/B.
        backbone = model_config.get('backbone', 'pixel')
        if backbone == 'decoupled':
            from acwm.model.dit.ddt import DecoupledVideoDiT
            dit_config.pop('num_layers', None)             # decoupled uses encoder/decoder counts
            dit_config['num_encoder_layers'] = model_config.get('num_encoder_layers', 7)
            dit_config['num_decoder_layers'] = model_config.get('num_decoder_layers', 3)
            dit_config['decoder_use_timestep'] = model_config.get('decoder_use_timestep', True)
            self.model = DecoupledVideoDiT(**dit_config)
        else:
            self.model = PixelVideoDiT(**dit_config)

        # Scheduler (flow matching), built directly to avoid touching the registry.
        scheduler_config = model_config.get('scheduler', 'FlowMatch')
        if isinstance(scheduler_config, str):
            if scheduler_config == 'FlowMatch':
                self.scheduler = FlowMatchScheduler()
            else:
                raise ValueError(f"Unknown scheduler type: {scheduler_config}")
        else:
            self.scheduler = scheduler_config

        self.scheduler.set_timesteps(model_config.get('training_timesteps', 1000), training=True)

        # ── JiT-style options (arXiv 2511.13720) ──────────────────────────────
        # prediction_type: 'x0'  -> network outputs the CLEAN frame (JiT; works in
        #                           pixel space), velocity is derived for loss/sampler.
        #                  'velocity' -> network outputs v = eps - x (old baseline;
        #                           JiT shows this fails catastrophically on pixels).
        self.prediction_type = model_config.get('prediction_type', 'x0')
        # loss_space for x0-prediction: 'v' (JiT-preferred, = ||x0_pred - x||^2 / (1-t)^2)
        #                                or 'x0' (plain ||x0_pred - x||^2).
        self.loss_space = model_config.get('loss_space', 'v')
        # time (sigma) sampling: 'logit_normal' (JiT) or 'uniform'.
        self.time_sampling = model_config.get('time_sampling', 'logit_normal')
        self.ln_mean = model_config.get('logit_normal_mean', -0.8)   # P_mean
        self.ln_std = model_config.get('logit_normal_std', 0.8)      # P_std
        self.noise_scale = model_config.get('noise_scale', 1.0)      # eps ~ N(0, noise_scale^2)
        self.sigma_clip = model_config.get('sigma_clip', 0.05)       # clip (1-t) denominator
        self.num_train_timesteps = self.scheduler.num_train_timesteps

    # ── pixel "encoder": just normalize to [-1, 1], channels-last ──────────────
    def encode_obs(self, o):
        # o: [B, T, 3, H, W] or [B, T, H, W, 3], values in [0, 1]
        # return: [B, T, H, W, 3] in [-1, 1]  (no VAE; identity spatial/temporal size)
        o = o * 2.0 - 1.0
        if o.shape[-1] == 3:
            pass                                  # already [B, T, H, W, 3]
        elif o.shape[2] == 3:
            o = o.permute(0, 1, 3, 4, 2).contiguous()
        return o

    def _sample_sigma(self, B, T, device):
        # sigma = noise level in z_t = (1-sigma)*x + sigma*eps  (sigma=0 clean, sigma=1 noise).
        if self.time_sampling == 'logit_normal':
            # JiT: logit(t_data) ~ N(P_mean, P_std), t_data = data fraction (clean at 1).
            u = torch.randn(B, T, device=device) * self.ln_std + self.ln_mean
            t_data = torch.sigmoid(u)
            sigma = 1.0 - t_data
        else:  # uniform over (0, 1)
            sigma = torch.rand(B, T, device=device)
        return sigma.clamp(1e-4, 1.0 - 1e-4)

    # ── JiT-style flow-matching training loss (x0-prediction) ──────────────────
    def training_loss(self, z, a, obs=None):  # obs accepted for trainer-call compat (unused here)
        # z = clean pixel frames x: [B, T, H, W, 3];  a: [B, T, A]
        B, T = z.shape[0], z.shape[1]
        x = z

        sigma = self._sample_sigma(B, T, x.device)           # [B, T]
        s = sigma.view(B, T, 1, 1, 1)
        eps = torch.randn_like(x) * self.noise_scale
        z_t = (1.0 - s) * x + s * eps                        # forward process
        t_model = sigma * self.num_train_timesteps           # [B, T] continuous in [0, 1000]

        net = self.model(z_t, t_model, a)

        if self.prediction_type == 'x0':
            x0_pred = net
            s_clip = s.clamp(min=self.sigma_clip)
            if self.loss_space == 'v':
                # ||v_pred - v||^2 with v = (x - z_t)/(1-t) == ||x0_pred - x||^2 / sigma_clip^2
                loss_map = ((x0_pred - x) / s_clip) ** 2
            else:  # plain x0-space MSE
                loss_map = (x0_pred - x) ** 2
        else:  # velocity baseline (JiT shows this fails on pixels)
            v_target = eps - x
            loss_map = (net - v_target) ** 2

        # optional motion-aware weighting (kept from baseline; default off)
        gamma = self.model_config.get('motion_weighting_gamma', 0.0)
        if gamma > 0:
            z_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
            diff = torch.abs(x - z_prev).mean(dim=-1, keepdim=True)
            loss_map = loss_map * (1.0 + gamma * diff)

        return loss_map.mean()

    def full_train_loss(self, o_t, a):
        # o_t: [B, T, H, W, 3] (or [B, T, 3, H, W]); a: [B, T, A]
        a = a.clone()
        a[:, -1, :] = 0
        z = self.encode_obs(o_t)
        return self.training_loss(z, a)

    def _to_velocity(self, net, z_t, sigma):
        # Convert model output to the flow-matching velocity v=eps-x for the Euler step.
        if self.prediction_type == 'x0':
            s = max(float(sigma), self.sigma_clip)
            return (z_t - net) / s          # = (z_t - x0_pred)/sigma
        return net                          # already velocity

    # ── sampling: pixel-space denoising (no VAE decode) ────────────────────────
    def generate(self, o_0, a, num_inference_steps=50, noise_level=0.0, mode="parallel"):
        # o_0: [B, H, W, 3] in [0, 1];  a: [B, T_pixel, A]
        # return: [B, T_pixel, H, W, 3] in [0, 1]
        B = o_0.shape[0]
        T_pixel = a.shape[1]
        device = o_0.device

        z_0 = self.encode_obs(o_0.unsqueeze(1))          # [B, 1, H, W, 3]

        # No temporal compression -> one diffusion frame per pixel frame.
        T_frames = T_pixel
        H, W, D = z_0.shape[2], z_0.shape[3], z_0.shape[4]

        old_training = self.scheduler.training
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps, training=False)

        if mode == "parallel":
            z = torch.randn(B, T_frames, H, W, D, device=device) * self.noise_scale
            if noise_level > 0:
                t_val_0 = torch.full((B, 1), noise_level, device=device)
                z_0_noisy, _ = self.scheduler.add_independent_noise(z_0, t_val_0)
                z[:, 0] = z_0_noisy.squeeze(1)
            else:
                z[:, 0] = z_0.squeeze(1)

            for i in tqdm(range(len(self.scheduler.timesteps)), desc="Denoising (Pixel/Parallel)"):
                t_val = self.scheduler.timesteps[i]
                sigma_i = self.scheduler.sigmas[i]
                t = torch.full((B, T_frames), t_val, device=device)
                if noise_level > 0:
                    t[:, 0] = torch.where(t_val > noise_level,
                                          torch.tensor(noise_level, device=device), t_val)
                else:
                    t[:, 0] = 0
                with torch.no_grad():
                    net = self.model(z, t, a)
                    v_pred = self._to_velocity(net, z, sigma_i)
                    z = self.scheduler.step(v_pred, t, z)
                    if noise_level == 0:
                        z[:, 0] = z_0.squeeze(1)

        elif mode == "autoregressive":
            z_all = z_0.clone()
            for t_idx in range(1, T_frames):
                z_next = torch.randn(B, 1, H, W, D, device=device) * self.noise_scale
                z_curr = torch.cat([z_all, z_next], dim=1)
                for i in range(len(self.scheduler.timesteps)):
                    t_val = self.scheduler.timesteps[i]
                    sigma_i = self.scheduler.sigmas[i]
                    t_seq = torch.zeros(B, t_idx + 1, device=device)
                    t_seq[:, -1] = t_val
                    L_curr = self.model.action_compress_rate * t_idx + 1
                    a_curr = a[:, :L_curr]
                    with torch.no_grad():
                        net = self.model(z_curr, t_seq, a_curr)
                        v_pred = self._to_velocity(net, z_curr, sigma_i)
                        z_curr = self.scheduler.step(v_pred, t_seq, z_curr)
                        z_curr[:, :-1] = z_all
                z_all = torch.cat([z_all, z_curr[:, -1:]], dim=1)
            z = z_all
        else:
            raise ValueError(f"Unknown generation mode: {mode}")

        if old_training:
            self.scheduler.set_timesteps(self.model_config.get('training_timesteps', 1000), training=True)

        # "Decode": just denormalize [-1, 1] -> [0, 1]. No VAE.
        video = ((z + 1.0) / 2.0).clamp(0, 1)
        return video

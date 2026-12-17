import torch
from torch import nn
import torch.nn.functional as F
from acwm.model.interface import DIT_CLASS_MAP, VAE_CLASS_MAP

class DiffusionForcing_WM(nn.Module):
    def __init__(self, model_name, model_config):
        super().__init__()
        self.model_name = model_name
        self.model_config = model_config
    
        # Filter DiT-specific keys to avoid passing VAE/Scheduler config to the DiT constructor
        dit_keys = [
            'in_channels', 'patch_size', 'dim', 'num_layers', 'num_heads',
            'action_dim', 'action_compress_rate', 'max_frames',
            'rope_config', 'action_dropout_prob', 'temporal_causal',
            'use_flash_attn', 'action_conditioning',
        ]
        dit_config = {k: v for k, v in model_config.items() if k in dit_keys}
        
        # Force temporal_causal=True for Diffusion Forcing
        dit_config['temporal_causal'] = True

        # Backbone: 'single' (default DiT) or 'decoupled' (ACWM-DDT encoder/decoder).
        # Same VAE-latent + v-prediction recipe either way -> swapping backbone is a clean A/B.
        backbone = model_config.get('backbone', 'single')
        if backbone == 'decoupled':
            from acwm.model.dit.ddt import DecoupledVideoDiT
            dit_config.pop('num_layers', None)
            dit_config['num_encoder_layers'] = model_config.get('num_encoder_layers', 7)
            dit_config['num_decoder_layers'] = model_config.get('num_decoder_layers', 3)
            dit_config['decoder_use_timestep'] = model_config.get('decoder_use_timestep', True)
            self.model = DecoupledVideoDiT(**dit_config)
        else:
            self.model = DIT_CLASS_MAP[model_name](**dit_config)
        self.vae = VAE_CLASS_MAP[model_config['vae_name']](*model_config.get('vae_config', []))
        
        # Handle scheduler instantiation
        scheduler_config = model_config.get('scheduler')
        if isinstance(scheduler_config, str):
            if scheduler_config == "FlowMatch":
                from acwm.model.diffusion.flow_matching import FlowMatchScheduler
                self.scheduler = FlowMatchScheduler()
            else:
                raise ValueError(f"Unknown scheduler type: {scheduler_config}")
        else:
            self.scheduler = scheduler_config
        
        # init the scheduler
        self.scheduler.set_timesteps(model_config['training_timesteps'], training=True)

        # ── Representation alignment (simplified REPA): align the decoupled encoder's
        # self-condition z to the clean frame's RGB (avg-pooled to the token grid). Training-only:
        # the projector lives in the wrapper (NOT self.model), so inference params are unchanged.
        self.align_weight = float(model_config.get('align_weight', 0.0))
        self.align_enabled = self.align_weight > 0 and backbone == 'decoupled'
        self.last_align = None
        if self.align_enabled:
            dim = dit_config['dim']
            self.align_proj = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(),
                nn.Linear(dim, dim), nn.SiLU(),
                nn.Linear(dim, 3),
            )

        # ── Action normalization: a' = (a - bias) * scale, applied at entry of BOTH training
        # and generate. Motivation (clothmove): raw actions are [vel xyz, flag=1] x2 with vel
        # std ~1e-3 vs constant flags at 1.0 -> the useful signal is ~1000x smaller than the
        # bias AND every real action nearly equals the null-action code (zeros, last dim = 1).
        # Normalizing makes velocities O(1) and zeroes the info-free flags.
        ab = model_config.get('action_bias'); asc = model_config.get('action_scale')
        self.action_norm = ab is not None and asc is not None
        if self.action_norm:
            self.register_buffer('action_bias', torch.tensor(ab, dtype=torch.float32), persistent=False)
            self.register_buffer('action_scale', torch.tensor(asc, dtype=torch.float32), persistent=False)

        # ── Novel: flow-residual representation alignment.
        # The residual of an intermediate DiT layer's per-frame features, feat[t+1]-feat[t],
        # is aligned (REPA-style cosine) to DINO features of the optical flow o_t->o_{t+1}.
        # Requires per-frame latents (SD-VAE), so z_t <-> frame t exactly.
        self.flow_align_weight = float(model_config.get('flow_align_weight', 0.0))
        self.flow_align_depth = int(model_config.get('flow_align_depth', 0))
        self.flow_align_enabled = self.flow_align_weight > 0 and self.flow_align_depth > 0
        self.last_flow_align = None
        if self.flow_align_enabled:
            dim = dit_config['dim']
            out_dim = int(model_config.get('flow_align_dim', 768))
            self.flow_align_proj = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(),
                nn.Linear(dim, dim), nn.SiLU(),
                nn.Linear(dim, out_dim),
            )

    
    def encode_obs(self, o):
        # o can be [B, T, 3, H, W] or [B, T, H, W, 3], values in [0, 1]
        # return: B, T_latent, H', W', D
        
        with torch.no_grad():
            # 1. Normalize [0, 1] -> [-1, 1]
            o = o * 2.0 - 1.0
            
            # 2. Ensure shape is [B, T, 3, H, W] for WanVAEWrapper
            if o.shape[-1] == 3:
                o = o.permute(0, 1, 4, 2, 3).contiguous()
            elif o.shape[2] == 3:
                # Already [B, T, 3, H, W]
                pass
                
            latent = self.vae.encode(o) # [B, T_latent, 16, H/8, W/8]
            # To [B, T_latent, H/8, W/8, 16] for DiT
            latent = latent.permute(0, 1, 3, 4, 2).contiguous()
        return latent
    
    
    def training_loss(self, z, a, obs=None, flow_dino=None, flow_w=None):
        # z: B, T', H', W', D ;  a: B, T_pixel, C_a ;  obs: for RGB align ;
        # flow_dino: B, T-1, h, w, 768 = DINO feats of optical flow o_t->o_{t+1} (for flow-residual align)
        # flow_w: B, T', h, w = RAFT flow magnitude at the latent grid (flow-weighted loss; optional)
        # return: scalar loss

        B, T = z.shape[0], z.shape[1]

        if self.action_norm:
            a = (a - self.action_bias) * self.action_scale

        # Sample independent timesteps for ALL frames (including first frame)
        t_indices = torch.randint(0, self.scheduler.timesteps.shape[0], (B, T), device=z.device)
        t_values = self.scheduler.timesteps[t_indices] # [B, T]

        # Add independent noise using the helper we added to FlowMatchScheduler
        z_t, eps = self.scheduler.add_independent_noise(z, t_values)

        do_align = self.align_enabled and obs is not None
        do_flow_align = self.flow_align_enabled and flow_dino is not None
        inter_feat = None
        if do_align:
            v_pred, enc_feat = self.model(z_t, t_values, a, return_features=True)
        elif do_flow_align:
            v_pred, inter_feat = self.model(z_t, t_values, a, return_feat_layer=self.flow_align_depth)
        else:
            v_pred = self.model(z_t, t_values, a)
        v_target = self.scheduler.training_target(z, eps, t_values)
        
        # Apply training weights
        weights = self.scheduler.training_weight(t_values) # [B, T]
        
        # Brainstormed: Motion-aware weighting for training
        # We can weight the loss by the amount of change in the ground truth latents.
        # This helps the model focus on moving objects.
        motion_weight = 1.0
        # Check both model_config and its nested training/model_config if any
        gamma = self.model_config.get('motion_weighting_gamma', 0.0)
        if gamma > 0:
            # Calculate temporal difference in latent space
            # For t=0, diff is 0. For t>0, diff is |z_t - z_{t-1}|
            z_prev = torch.cat([z[:, :1], z[:, :-1]], dim=1)
            diff = torch.abs(z - z_prev).mean(dim=-1, keepdim=True) # [B, T, H, W, 1]
            # Normalize diff locally or use raw? Let's use raw with a gamma.
            motion_weight = 1.0 + gamma * diff
            
        loss_map = (v_pred - v_target)**2
        
        # Brainstormed: Focal Loss for regression
        # Focus on hard-to-denoise parts (large errors)
        focal_alpha = self.model_config.get('focal_alpha', 0.0)
        if focal_alpha > 0:
            # weight = |error|^alpha
            # we use detached error for the weight to maintain stable gradients of MSE
            error = torch.abs(v_pred - v_target)
            focal_weight = (error.detach() + 1e-6) ** focal_alpha
            loss_map = loss_map * focal_weight

        if gamma > 0:
            loss_map = loss_map * motion_weight

        # Flow-weighted loss: per-pixel RAFT flow magnitude (latent grid) focuses the loss on
        # moving regions (cloth/pusher) instead of the static background that dominates raw MSE.
        # Normalized to mean 1 per sample so the overall loss scale is unchanged.
        if flow_w is not None:
            floor = float(self.model_config.get('flow_loss_floor', 0.1))
            wmap = floor + flow_w.to(z.device).float()                     # [B,T,h,w]
            wmap = wmap / (wmap.mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
            loss_map = loss_map * wmap.unsqueeze(-1)

        loss = (weights.view(B, T, 1, 1, 1) * loss_map).mean()

        # Representation alignment: encoder self-condition -> clean frame RGB (avg-pooled).
        if do_align:
            align = self._alignment_loss(enc_feat, obs)
            self.last_align = align.detach()
            loss = loss + self.align_weight * align

        # Flow-residual alignment: (feat[t+1]-feat[t]) proj -> cosine-align to DINO(flow o_t->o_{t+1}).
        if do_flow_align:
            fa = self._flow_align_loss(inter_feat, flow_dino)
            self.last_flow_align = fa.detach()
            loss = loss + self.flow_align_weight * fa

        return loss

    def _flow_align_loss(self, inter_feat, flow_dino):
        # inter_feat: [B, T, h, w, dim] (per-frame, SD-VAE);  flow_dino: [B, T-1, h, w, 768]
        residual = inter_feat[:, 1:] - inter_feat[:, :-1]        # [B, T-1, h, w, dim]
        pred = self.flow_align_proj(residual)                   # [B, T-1, h, w, 768]
        pred_n = F.normalize(pred.float(), dim=-1)
        tgt_n = F.normalize(flow_dino.float(), dim=-1)
        return (1.0 - (pred_n * tgt_n).sum(-1)).mean()          # REPA-style cosine (1 - cos)

    def _alignment_loss(self, enc_feat, obs):
        # enc_feat: [B, T_lat, h, w, dim]   obs: [B, T_pix, 3, H, W] in [0,1]
        B, T_lat, h, w, _ = enc_feat.shape
        # temporal-subsample obs to the latent frames (latent j <- pixel frame ~ compress_rate*j)
        cr = getattr(self.model, 'action_compress_rate', 4)
        idx = (torch.arange(T_lat, device=obs.device) * cr).clamp(max=obs.shape[1] - 1)
        frames = obs[:, idx]                                   # [B, T_lat, 3, H, W]
        frames = frames.reshape(B * T_lat, frames.shape[2], frames.shape[3], frames.shape[4])
        target = F.adaptive_avg_pool2d(frames, (h, w))         # [B*T_lat, 3, h, w]
        target = target.reshape(B, T_lat, 3, h, w).permute(0, 1, 3, 4, 2).contiguous()  # [B,T_lat,h,w,3]
        pred = self.align_proj(enc_feat)                       # [B,T_lat,h,w,3]
        return ((pred - target) ** 2).mean()

    def full_train_loss(self, o_t, a):
        # o_t: B, T_pixel, H, W, 3
        # a: B, T_pixel, C_a
        # return: loss
        
        # zero out the last action since it's not used for training
        a = a.clone()
        a[:, -1, :] = 0 
        
        # encode the obs
        z = self.encode_obs(o_t) # B, T', H', W', D
        
        # add noise and get training loss
        loss = self.training_loss(z, a)
        return loss
    
    
    def generate(self, o_0, a, num_inference_steps=50, noise_level=0.0, mode="autoregressive"):
        # o_0: B, H, W, 3
        # a: B, T_pixel, A
        # return: B, T_pixel, H, W, 3
        
        # Diffusion Forcing (Causal) can be run in two modes:
        # 1. "parallel": Denoise the whole sequence at once (fastest, uses causal mask)
        # 2. "autoregressive": Denoise one frame at a time (more stable for long horizons)
        
        B = o_0.shape[0]
        T_pixel = a.shape[1]
        device = o_0.device

        if self.action_norm:
            a = (a - self.action_bias.to(device)) * self.action_scale.to(device)

        # 1. Encode first frame
        z_0 = self.encode_obs(o_0.unsqueeze(1)) # [B, 1, H', W', 16]

        # 2. Determine latent shape
        # temporal_compress_rate=4 for WanVAE, =1 for FluxVAE (frame-independent)
        tcr = self.model_config.get('temporal_compress_rate', 4)
        T_latent = (T_pixel - 1) // tcr + 1 if tcr > 1 else T_pixel
        H_prime, W_prime = z_0.shape[2], z_0.shape[3]
        D = z_0.shape[4] # 16
        
        # Save old scheduler state
        old_training = self.scheduler.training
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps, training=False)
        
        from tqdm import tqdm
        
        if mode == "parallel":
            # 3. Initialize latent sequence with noise
            z = torch.randn(B, T_latent, H_prime, W_prime, D, device=device)
            
            # 4. Handle first frame noise level
            if noise_level > 0:
                t_val_0 = torch.full((B, 1), noise_level, device=device)
                z_0_noisy, _ = self.scheduler.add_independent_noise(z_0, t_val_0)
                z[:, 0] = z_0_noisy.squeeze(1)
            else:
                z[:, 0] = z_0.squeeze(1)
            
            # 5. Denoising loop
            for i in tqdm(range(len(self.scheduler.timesteps)), desc="Denoising (Parallel)"):
                t_val = self.scheduler.timesteps[i]
                t = torch.full((B, T_latent), t_val, device=device)
                
                if noise_level > 0:
                    t[:, 0] = torch.where(t_val > noise_level, torch.tensor(noise_level, device=device), t_val)
                else:
                    t[:, 0] = 0
                
                with torch.no_grad():
                    v_pred = self.model(z, t, a)
                    z = self.scheduler.step(v_pred, t, z)
                    
                    if noise_level == 0:
                        z[:, 0] = z_0.squeeze(1)
                        
        elif mode == "autoregressive":
            # 3. Start with only the first frame
            z_all = z_0.clone() # [B, 1, H', W', D]
            
            # 4. Roll the window frame by frame
            for t_idx in range(1, T_latent):
                # a. Add a new noisy frame to the end
                z_next = torch.randn(B, 1, H_prime, W_prime, D, device=device)
                z_curr = torch.cat([z_all, z_next], dim=1) # [B, t+1, ...]
                
                # b. Denoise only the LAST frame in the current sequence
                for i in range(len(self.scheduler.timesteps)):
                    t_val = self.scheduler.timesteps[i]
                    # History is clean (t=0), last frame is noisy (t=t_val)
                    t_seq = torch.zeros(B, t_idx + 1, device=device)
                    t_seq[:, -1] = t_val
                    
                    # Correct actions for current length
                    L_curr = self.model.action_compress_rate * t_idx + 1
                    a_curr = a[:, :L_curr]
                    
                    with torch.no_grad():
                        v_pred = self.model(z_curr, t_seq, a_curr)
                        z_curr = self.scheduler.step(v_pred, t_seq, z_curr)
                        
                        # Fix history frames (optional but recommended for stability)
                        z_curr[:, :-1] = z_all
                
                # c. Record the clean result for the next iteration
                z_all = torch.cat([z_all, z_curr[:, -1:]], dim=1)
            
            z = z_all
        else:
            raise ValueError(f"Unknown generation mode: {mode}")

        # Restore scheduler state
        if old_training:
            self.scheduler.set_timesteps(self.model_config['training_timesteps'], training=True)
            
        # 6. Decode back to pixels
        with torch.no_grad():
            z_for_vae = z.permute(0, 1, 4, 2, 3).contiguous()
            video_recon = self.vae.decode_to_pixel(z_for_vae)
            video_recon = (video_recon + 1.0) / 2.0
            video_recon = video_recon.permute(0, 1, 3, 4, 2).contiguous().clamp(0, 1)
        
        return video_recon

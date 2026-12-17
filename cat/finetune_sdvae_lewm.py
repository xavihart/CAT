"""LeWM-style control-aware fine-tuning of SD-VAE on clothmove (arXiv 2603.19312 adapted).

L = recon(L1 + LPIPS, dec(z_t) vs o_t)                       # keeps the codec decodable
  + w_pred * || pred_phi(z_t, a_norm_t) - z_{t+1} ||^2       # LeWM action-conditioned latent
                                                             #   prediction, NO stop-grad (grads
                                                             #   flow into encoder via input+target)
  [+ lam * SIGReg(z)]                                        # optional twin: Epps-Pulley Gaussianity
                                                             #   over M random 1-d projections

z = AutoencoderKL(sd-vae-ft-mse).encode(o).latent_dist.mean * 0.18215 (spatial [4,30,30]).
Predictor = small spatial transformer over latent tokens with AdaLN action conditioning (~10M).
Actions normalized with the clothmove anorm stats (standing practice).
"""
import os, sys, time, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model"))
os.environ.setdefault("ACWM_DATA_ROOT", os.path.join(PROJ, "data"))
from acwm.dataset.dataset import RoboticsDatasetWrapper
from acwm.dataset.data_config import get_config_by_name
from diffusers import AutoencoderKL
import lpips

SCALE = 0.18215
# per-env action normalization (clothmove needs anorm; push_cube actions are already unit-scale)
A_NORM = {
    "clothmove": (torch.tensor([0., 0., 0., 1., 0., 0., 0., 1.]),
                  torch.tensor([1523., 1570., 1212., 0., 1522., 1584., 1213., 0.])),
    "push_cube": (torch.zeros(2), torch.ones(2)),
    # dims 0/2 constant zero; active dims std 0.005 / 0.0203 -> scale to ~unit
    "pour_water": (torch.zeros(4), torch.tensor([0., 200., 0., 49.])),
    # full standardization (a-mean)/std; measured on ind_train 2026-08-02
    "robot_arm": (torch.tensor([0.0009, 0.0668, 0.0015, 0.0473, 0., -0.0717, 0.0062]),
                  torch.tensor([25.4, 7.9, 38.8, 8.2, 222.2, 5.9, 16.4])),
    # dpos/drot standardized, gripper (+-1) left as is; measured on ind_train 2026-09-28
    "stack_cube": (torch.tensor([0.0069, 0.0101, -0.0084, 0.003, 0.0019, -0.0021, 0.]),
                   torch.tensor([29.2, 19.3, 17.1, 19.0, 11.9, 17.9, 1.])),
    # absolute pusher / joint-target positions, standardized on ind_train (2026-10-15); constant dims -> scale 0
    "reacher": (torch.tensor([-0.008, 0.0001]), torch.tensor([0.628, 0.599])),
    "push_rope": (torch.tensor([0.029, -0.0152]), torch.tensor([0.859, 0.771])),
    "push_sand": (torch.tensor([0.0226, 0.899, 0.0101, 0., -0.0221, 0., 0.5821]),
                  torch.tensor([0.728, 0., 0.744, 0., 1.408, 0., 2.528])),
}


# ── predictor: latent [B,4,30,30] -> tokens -> AdaLN transformer -> latent ────
class AdaLNBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c).unsqueeze(1).chunk(6, dim=-1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + s2) + b2
        x = x + g2 * self.mlp(h)
        return x


class PredictorNet(nn.Module):
    def __init__(self, in_ch=4, patch=2, dim=384, layers=6, heads=6, action_dim=8, latent_hw=30, hist=1):
        super().__init__()
        self.grid = latent_hw // patch                               # 30->15 (240px), 16->8 (128px)
        self.proj = nn.Conv2d(in_ch * hist, dim, patch, patch)       # hist>1: z_t plus past latent differences
        self.pos = nn.Parameter(torch.zeros(1, self.grid * self.grid, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.a_mlp = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([AdaLNBlock(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, patch * patch * in_ch)
        self.patch = patch; self.in_ch = in_ch

    def forward(self, z, a, past=None):
        B = z.shape[0]
        inp = z if past is None else torch.cat([z] + [z - q for q in past], 1)   # past: [z_{t-1}, z_{t-2}, ...]
        x = self.proj(inp).flatten(2).transpose(1, 2) + self.pos     # [B,225,dim]
        c = self.a_mlp(a)
        for blk in self.blocks:
            x = blk(x, c)
        x = self.out(self.norm(x))                                   # [B,grid^2,p*p*C]
        h = w = self.grid; p = self.patch
        x = x.view(B, h, w, p, p, self.in_ch).permute(0, 5, 1, 3, 2, 4).reshape(B, self.in_ch, h * p, w * p)
        return z + x                                                 # residual: predict delta


class InverseNet(nn.Module):
    """a_t from (z_t, z_{t+1}): penalizes codes that discard the action-relevant state."""
    def __init__(self, in_ch=4, action_dim=8, dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * in_ch, dim // 2, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(dim // 2, dim, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(dim, dim, 3, 1, 1), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, action_dim))

    def forward(self, z0, z1):
        return self.net(torch.cat([z0, z1 - z0], 1))


def sigreg(z_flat, M=1024):
    """Epps-Pulley test statistic vs N(0,1), averaged over M random unit projections.
    z_flat: [B, D]. Closed form with N(0,1) weight measure."""
    B, D = z_flat.shape
    u = torch.randn(D, M, device=z_flat.device)
    u = u / (u.norm(dim=0, keepdim=True) + 1e-8)
    h = z_flat @ u                                                   # [B, M]
    d2 = (h.unsqueeze(0) - h.unsqueeze(1)) ** 2                      # [B,B,M]
    t1 = torch.exp(-d2 / 2).mean(dim=(0, 1))                         # [M]
    t2 = (2.0 / np.sqrt(2.0)) * torch.exp(-h ** 2 / 4).mean(dim=0)
    T = t1 - t2 + 1.0 / np.sqrt(3.0)
    return T.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)                          # ckpt dir
    ap.add_argument("--env", default="clothmove")
    ap.add_argument("--sigreg", type=float, default=0.0)             # 0 = off; 0.1 = LeWM twin
    ap.add_argument("--pred_norm", action="store_true",
                    help="scale-invariant pred loss: MSE / Var(z1.detach()) (removes shrink incentive)")
    ap.add_argument("--no_recon", action="store_true",
                    help="drop the reconstruction loss entirely (pure LeWM ablation; decoder gets no grad)")
    ap.add_argument("--w_pred", type=float, default=1.0)
    ap.add_argument("--horizon", type=int, default=1,
                    help="open-loop latent rollout length for the pred loss (1 = LeWM one-step)")
    ap.add_argument("--w_inv", type=float, default=0.0,
                    help="inverse-dynamics loss weight: predict a_t from (z_t, z_{t+1})")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr_vae", type=float, default=1e-5)
    ap.add_argument("--lr_pred", type=float, default=1e-4)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action_shift", type=int, default=0, choices=[0, 1],
                    help="1: transition k->k+1 is driven by action k+1 (push_cube logs o_t AFTER applying a_t)")
    ap.add_argument("--w_motion", type=float, default=0.0,
                    help="motion-collapse guard: penalize relu(1 - m/(floor*m_ref))^2, m = E|z1-z0|^2 / 2Var(z) with Var "
                         "over ALL latent elements (= latent_probe copy_rel), m_ref the same for the frozen stock encoder")
    ap.add_argument("--motion_floor", type=float, default=0.5,
                    help="guard floor as a fraction of stock motion (recon-only fine-tuning itself lands at 0.47-0.65)")
    ap.add_argument("--pred_ratio", action="store_true",
                    help="pred loss / copy-last error E|z1-z0|^2 (not detached): shrinking motion no longer pays")
    ap.add_argument("--pred_sg", action="store_true",
                    help="stop-grad on the pred target z_{t+1}: the encoder can make z_t more predictive of the future "
                         "but cannot make the future easier to guess (the target-side shortcut behind motion collapse)")
    ap.add_argument("--w_pix", type=float, default=0.0,
                    help="pixel-space prediction: (L1 + LPIPS)(dec(pred(z_t, a_t)), o_{t+1}); scale-free, so shrinking "
                         "the code cannot cheapen it, and it rewards keeping the moving content decodable")
    ap.add_argument("--dec_steps", type=int, default=0,
                    help="after fine-tuning: freeze the encoder of best.pt and train the decoder alone on recon for this "
                         "many steps (the latents the WM sees are unchanged; recovers the decoder side of the recon tax)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hist", type=int, default=1,
                    help="predictor sees z_t and the latent differences to the previous hist-1 frames (velocity "
                         "is not identifiable from one frame; without history the encoder can only shrink it)")
    ap.add_argument("--w_dino", type=float, default=0.0,
                    help="VA-VAE-style alignment of the final latent to frozen DINOv2 patch features: a linear 1x1 "
                         "projector on the 2x2-packed latent, margin-cosine + margin distance-matrix losses (soft)")
    ap.add_argument("--dino_m1", type=float, default=0.5, help="cosine margin: no loss once cos > 1 - m1")
    ap.add_argument("--dino_m2", type=float, default=0.25, help="distance-matrix margin")
    ap.add_argument("--action_mode", default="real", choices=["real", "zero", "shuffle"],
                    help="control: zero = action-free temporal prediction; shuffle = actions permuted across the batch")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = os.environ.get("FT_DEVICE", "cuda")                    # cpu for local smoke tests

    if args.env == "rt1":                                            # real robot, nano-world-model split + 256x256
        import rt1_data
        A_BIAS, A_SCALE = rt1_data.a_norm()
        latent_hw = 32
    else:
        A_BIAS, A_SCALE = A_NORM[args.env]
        latent_hw = get_config_by_name(args.env).obs_shape[-1] // 8  # SD-VAE 8x: 240->30, 128->16
    vae = AutoencoderKL.from_pretrained(os.environ.get("SDVAE_PATH", "stabilityai/sd-vae-ft-mse")).to(device).train()
    global SCALE
    SCALE = vae.config.scaling_factor                                # 0.18215 SD-VAE; 0.2614 for the 16-ch KL-f8
    LC = vae.config.latent_channels
    pred = PredictorNet(in_ch=LC, action_dim=A_BIAS.shape[0], latent_hw=latent_hw, hist=args.hist).to(device).train()
    print(f"[lewm-ft] vae {sum(p.numel() for p in vae.parameters())/1e6:.1f}M  "
          f"pred {sum(p.numel() for p in pred.parameters())/1e6:.1f}M  sigreg={args.sigreg}", flush=True)
    # frozen stock encoder: motion floor for the guard, and the ft_mratio diagnostic for every arm
    ref = AutoencoderKL.from_pretrained(os.environ.get("SDVAE_PATH", "stabilityai/sd-vae-ft-mse")).to(device).eval()
    del ref.decoder
    for p in ref.parameters(): p.requires_grad_(False)
    inv = InverseNet(in_ch=LC, action_dim=A_BIAS.shape[0]).to(device).train() if args.w_inv > 0 else None
    dino = dproj = None
    if args.w_dino > 0:                                              # frozen teacher (timm, local safetensors)
        import timm
        from safetensors.torch import load_file
        dino = timm.create_model("vit_base_patch14_dinov2", pretrained=False, dynamic_img_size=True)
        dino.load_state_dict(load_file(os.environ["DINO_PATH"]), strict=True)
        dino = dino.to(device).eval()
        for p_ in dino.parameters(): p_.requires_grad_(False)
        dproj = torch.nn.Conv2d(4 * LC, dino.embed_dim, 1).to(device).train()   # deliberately weak: linear, per position
        print(f"[lewm-ft] DINOv2 teacher on, w_dino={args.w_dino} m1={args.dino_m1} m2={args.dino_m2}", flush=True)
    perc = lpips.LPIPS(net="vgg").to(device).eval()
    for p in perc.parameters(): p.requires_grad_(False)

    if args.env == "rt1":
        ds = rt1_data.RT1Clips("train", seq_len=args.horizon + args.hist)
    else:
        ds = RoboticsDatasetWrapper.get_dataset(args.env, split="ind_train", max_trajs=40000,
                                                seq_len=args.horizon + args.hist)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                                     pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    if args.env == "rt1":
        ev = rt1_data.RT1Clips("val", seq_len=1 + args.hist, n_items=500)        # evaluate() visits every 10th -> 50 pairs
    else:
        ev = RoboticsDatasetWrapper.get_dataset(args.env, split="ind_test", max_trajs=50, seq_len=1 + args.hist,
                                                test_middle_window=True, test_seed=1234)
    ab, asc = A_BIAS.to(device), A_SCALE.to(device)

    opt = torch.optim.AdamW([
        {"params": vae.parameters(), "lr": args.lr_vae},
        {"params": list(pred.parameters()) + (list(inv.parameters()) if inv else []) + (list(dproj.parameters()) if dproj else []), "lr": args.lr_pred},
    ], betas=(0.9, 0.99), weight_decay=1e-4)

    def encode(o):                                                   # o [B,3,H,W] in [0,1], WITH grad
        return vae.encode(o * 2 - 1).latent_dist.mean * SCALE

    IMN_M = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    IMN_S = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def dino_loss(o_, z_):                                            # o_ [B,3,H,W] in [0,1]; z_ [B,4,h,w] (with grad)
        g = z_.shape[-1] // 2
        with torch.no_grad():
            x_ = F.interpolate(o_, size=(14 * g, 14 * g), mode="bicubic", align_corners=False)
            f_ = dino.forward_features((x_ - IMN_M) / IMN_S)[:, dino.num_prefix_tokens:]      # [B,g*g,D]
            f_ = F.normalize(f_, dim=-1)
        q_ = dproj(F.pixel_unshuffle(z_, 2)).flatten(2).transpose(1, 2)                       # [B,g*g,D]
        q_ = F.normalize(q_, dim=-1)
        l_cos = F.relu(1 - args.dino_m1 - (q_ * f_).sum(-1)).mean()
        l_dms = F.relu((q_ @ q_.transpose(1, 2) - f_ @ f_.transpose(1, 2)).abs() - args.dino_m2).mean()
        return l_cos + l_dms, float((q_ * f_).sum(-1).mean())

    def motion(z0_, z1_):                                            # copy_rel: global var, not per-element
        return ((z1_ - z0_) ** 2).mean() / (2 * z0_.var() + 1e-8)

    @torch.no_grad()
    def evaluate():
        vae.eval(); pred.eval()
        ps, pe, pn, mv = [], [], [], np.zeros(4)
        for i in range(0, len(ev), 10):
            it = ev[i]
            o = it["obs"].to(device)                                 # [2,3,240,240]
            h0 = args.hist - 1                                       # index of z_t in the window
            a = ((it["action"][h0 + args.action_shift].to(device).float() - ab) * asc).unsqueeze(0)
            if args.action_mode == "zero": a = torch.zeros_like(a)
            elif args.action_mode == "shuffle":
                a = ((ev[(i + 37) % len(ev)]["action"][h0 + args.action_shift].to(device).float() - ab) * asc).unsqueeze(0)
            past = [encode(o[h0 - k:h0 - k + 1]) for k in range(1, args.hist)] or None
            o = o[h0:]
            z0, z1 = encode(o[0:1]), encode(o[1:2])
            rec = (vae.decode(z0 / SCALE).sample * 0.5 + 0.5).clamp(0, 1)
            mse = float(((rec - o[0:1]) ** 2).mean())
            ps.append(10 * np.log10(1.0 / (mse + 1e-10)))
            pe.append(float(((pred(z0, a, past) - z1) ** 2).mean()))
            pn.append(pe[-1] / float(((z1 - z0) ** 2).mean() + 1e-8))  # vs copy-last: scale-free
            r = ref.encode(o * 2 - 1).latent_dist.mean
            mv += [float(((z1 - z0) ** 2).mean()), float(z0.var()),
                   float(((r[1] - r[0]) ** 2).mean()), float(r[0].var())]
        vae.train(); pred.train()
        evaluate.rel = float(np.mean(pn))
        evaluate.mratio = float((mv[0] / mv[1]) / (mv[2] / mv[3] + 1e-12))  # tuned/stock copy_rel on eval pairs
        return float(np.mean(ps)), float(np.mean(pe))

    p0, e0 = evaluate()
    print(f"[lewm-ft] init: recon PSNR {p0:.2f}  pred-err {e0:.4f}", flush=True)

    step = 0; t0 = time.time(); diter = iter(dl); best = -1
    while step < args.steps:
        try: b = next(diter)
        except StopIteration: diter = iter(dl); b = next(diter)
        o = b["obs"].to(device, non_blocking=True)                   # [B,K+1,3,240,240]
        B, K1 = o.shape[:2]
        acts = (b["action"][:, args.action_shift:args.action_shift + K1 - 1].to(device).float() - ab) * asc       # [B,K,A] normalized
        if args.action_mode == "zero": acts = torch.zeros_like(acts)
        elif args.action_mode == "shuffle": acts = acts[torch.randperm(B, device=device)]
        a = acts[:, 0]
        z = encode(o.flatten(0, 1)).unflatten(0, (B, K1))            # no stop-grad (LeWM)
        h0 = args.hist - 1                                           # history frames come first in the window
        past = [z[:, h0 - k] for k in range(1, args.hist)] or None   # [z_{t-1}, z_{t-2}, ...]
        if h0:
            z, o, acts = z[:, h0:], o[:, h0:], acts[:, h0:]; K1 -= h0; a = acts[:, 0]
        z0, z1 = z[:, 0], z[:, 1]
        if args.no_recon:
            l_rec = torch.zeros((), device=device)
        else:
            rec = vae.decode(z0 / SCALE).sample * 0.5 + 0.5
            l_rec = F.l1_loss(rec, o[:, 0]) + perc(rec * 2 - 1, o[:, 0] * 2 - 1).mean()
        zh, l_pred = z0, 0.0
        for k in range(K1 - 1):                                      # open-loop rollout
            zin = zh
            zh = pred(zh, acts[:, k], past)
            if past is not None: past = [zin] + past[:-1]
            if k == 0:
                zh1 = zh
            tgt = z[:, k + 1].detach() if args.pred_sg else z[:, k + 1]
            l_pred = l_pred + F.mse_loss(zh, tgt) / (K1 - 1)
        l_pix = torch.zeros((), device=device)
        if args.w_pix > 0:
            prd = vae.decode(zh1 / SCALE).sample * 0.5 + 0.5
            l_pix = F.l1_loss(prd, o[:, 1]) + perc(prd * 2 - 1, o[:, 1] * 2 - 1).mean()
        if args.pred_ratio:
            l_pred = l_pred / (((z1 - z0) ** 2).mean() + 1e-6)
        if args.pred_norm:                                           # scale-invariant: shrinking z
            l_pred = l_pred / (z1.detach().var() + 1e-6)             # no longer cheapens the loss
        loss = l_rec + args.w_pred * l_pred + args.w_pix * l_pix
        if args.sigreg > 0:
            loss = loss + args.sigreg * sigreg(z0.flatten(1))
        l_mot = torch.zeros((), device=device)
        if args.w_motion > 0:
            with torch.no_grad():
                zr = ref.encode(o[:, :2].flatten(0, 1) * 2 - 1).latent_dist.mean.unflatten(0, (B, 2))
                m_ref = motion(zr[:, 0], zr[:, 1])
            m = motion(z0, z1)
            l_mot = F.relu(1 - m / (args.motion_floor * m_ref + 1e-8)) ** 2
            loss = loss + args.w_motion * l_mot
        l_dino = torch.zeros((), device=device)
        if dino is not None:
            l_dino, dino_cos = dino_loss(o[:, 0], z0)
            loss = loss + args.w_dino * l_dino
        l_inv = torch.zeros((), device=device)
        if inv is not None:
            l_inv = F.mse_loss(inv(z0, z1), a)
            loss = loss + args.w_inv * l_inv
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(vae.parameters()) + list(pred.parameters())
                                       + (list(inv.parameters()) if inv else []) + (list(dproj.parameters()) if dproj else []), 1.0)
        opt.step(); step += 1
        if step % 50 == 0:
            print(f"[lewm-ft] {step:6d} loss {loss.item():.4f} (rec {l_rec.item():.4f} pred {float(l_pred):.4f} pix {l_pix.item():.4f} inv {l_inv.item():.4f} mot {l_mot.item():.4f} dino {l_dino.item():.4f}) "
                  f"{step/(time.time()-t0):.2f} it/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            p, e = evaluate()
            print(f"[lewm-ft] === EVAL {step}: recon PSNR {p:.2f}  pred-err {e:.4f}", flush=True)
            print("JSONL " + json.dumps({"event": "eval", "stage": "ft", "step": step, "ft_psnr": p,
                                         "ft_pred_err": e, "ft_pred_rel": evaluate.rel, "ft_mratio": evaluate.mratio,
                                         "ft_inv": l_inv.item(), "ft_mot": l_mot.item(), "ft_loss": loss.item(),
                                         "ft_dino": l_dino.item(), "ft_dino_cos": dino_cos if dino is not None else 0.0}), flush=True)
            torch.save({"vae": vae.state_dict(), "pred": pred.state_dict(), "step": step,
                        "psnr": p, "pred_err": e}, os.path.join(args.out, "latest.pt"))
            score = p - 10 * e                                        # decodable AND predictable
            if score > best:
                best = score
                torch.save({"vae": vae.state_dict(), "pred": pred.state_dict(), "step": step,
                            "psnr": p, "pred_err": e}, os.path.join(args.out, "best.pt"))
    if args.dec_steps > 0:                                           # decoder-only phase on best.pt's encoder
        if os.environ.get("KEEP_FT_CKPT"):                           # rPSNR study: keep the pre-refinement codec too
            import shutil; shutil.copy(os.path.join(args.out, "best.pt"), os.path.join(args.out, "best_ft.pt"))
        ck = torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)
        vae.load_state_dict(ck["vae"]); pred.load_state_dict(ck["pred"])
        enc_step = ck["step"]
        for p_ in list(vae.encoder.parameters()) + list(vae.quant_conv.parameters()):
            p_.requires_grad_(False)
        dparams = list(vae.post_quant_conv.parameters()) + list(vae.decoder.parameters())
        dopt = torch.optim.AdamW(dparams, lr=args.lr_vae, betas=(0.9, 0.99), weight_decay=1e-4)
        best_p = ck["psnr"]
        for ds_ in range(1, args.dec_steps + 1):
            try: b = next(diter)
            except StopIteration: diter = iter(dl); b = next(diter)
            o0 = b["obs"][:, 0].to(device, non_blocking=True)
            with torch.no_grad():
                z0 = encode(o0)
            rec = vae.decode(z0 / SCALE).sample * 0.5 + 0.5
            l_rec = F.l1_loss(rec, o0) + perc(rec * 2 - 1, o0 * 2 - 1).mean()
            dopt.zero_grad(set_to_none=True); l_rec.backward()
            torch.nn.utils.clip_grad_norm_(dparams, 1.0); dopt.step()
            if ds_ % 50 == 0:
                print(f"[lewm-ft] dec {ds_:6d} rec {l_rec.item():.4f}", flush=True)
            if ds_ % args.eval_every == 0 or ds_ == args.dec_steps:
                p, e = evaluate()
                print("JSONL " + json.dumps({"event": "eval", "stage": "ft_dec", "step": args.steps + ds_, "ft_psnr": p,
                                             "ft_pred_err": e, "ft_pred_rel": evaluate.rel, "ft_mratio": evaluate.mratio,
                                             "enc_step": enc_step}), flush=True)
                if p > best_p:                                        # encoder frozen: only recon can change
                    best_p = p
                    torch.save({"vae": vae.state_dict(), "pred": pred.state_dict(), "step": args.steps + ds_,
                                "enc_step": enc_step, "psnr": p, "pred_err": e}, os.path.join(args.out, "best.pt"))
    print("[lewm-ft] DONE", flush=True)


if __name__ == "__main__":
    main()

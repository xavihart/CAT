"""Evaluate a DiffusionForcing_WM checkpoint with PSNR + masked-MSE + TRACK-ERROR (CoTracker),
using the middle-window protocol (one fixed-seed middle window per test trajectory, all 50 ind
+ 50 ood). This is the deformable-sensitive eval for the cloth flow-weighting A/B.

Usage (GPU): python eval/eval_wm_tracks.py --cfg <yaml> --ckpt <pt> [--env clothmove]
"""
import os, sys, argparse, json
import numpy as np
import torch

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))
AR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model")
sys.path.insert(0, AR); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ACWM_DATA_ROOT", os.path.join(PROJ, "data"))
os.environ.setdefault("WAN_VAE_PATH", os.path.join(PROJ, "checkpoints/Wan2.1_VAE.pth"))
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
import yaml
from acwm.model.interface import get_dynamics_class
from acwm.dataset.data_config import get_config_by_name
from acwm.dataset.dataset import RoboticsDatasetWrapper
from track_metric import track_error

SCHED_BUF = {"scheduler.sigmas", "scheduler.timesteps", "scheduler.linear_timesteps_weights"}


def load_model(cfg_path, ckpt_path, device):
    config = yaml.safe_load(os.path.expandvars(open(cfg_path).read()))
    # released-model configs specify dims via model_type (e.g. dit_s) — merge the spec
    model_type = config.get("model_type")
    if model_type:
        with open(os.path.join(AR, "configs/model", f"{model_type}.yaml")) as f:
            spec = yaml.safe_load(f)
        merged = dict(spec.get("model_config", {}))
        merged.update(config.get("model_config", {}))
        config["model_config"] = merged
    config["model_config"]["action_dim"] = get_config_by_name(config["dataset"]["name"]).action_dim
    model = get_dynamics_class(config["dynamics_class"])(config["model_name"], config["model_config"])
    model.to(device).eval()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["model_state_dict"].items()
          if (k[7:] if k.startswith("module.") else k) not in SCHED_BUF}
    model.load_state_dict(sd, strict=False)
    return model, config, ck.get("step", "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--env", default="clothmove")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n", type=int, default=50, help="trajectories per split (50 = full protocol)")
    ap.add_argument("--mode", default="parallel")
    ap.add_argument("--tag", default="wm_tracks")
    ap.add_argument("--zero_actions", action="store_true",
                    help="counterfactual: zero the action sequence (action-agnostic rollout)")
    ap.add_argument("--save_vids", default=None,
                    help="dir to dump per-traj gt/pred mp4 pairs (for offline physics metrics)")
    args = ap.parse_args()
    device = "cuda"
    MOVE_THR, MOVE_DT = float(os.environ.get("MOVE_THR", 10 / 255)), int(os.environ.get("MOVE_DT", 4))
    model, config, step = load_model(args.cfg, args.ckpt, device)
    seq_len = config["dataset"]["seq_len"]
    print(f"[trk] ckpt step {step}  env {args.env}  seq_len {seq_len}", flush=True)

    out = {}
    for split in ["ind_test", "ood_test"]:
        ds = RoboticsDatasetWrapper.get_dataset(
            args.env, split=split, max_trajs=args.n, seq_len=seq_len,
            obs_shape=tuple(config["dataset"]["obs_shape"]),
            test_middle_window=True, test_seed=config["dataset"].get("test_seed", 1234))
        mses, mmses, psnrs, te_all, te_mov, steps, pm, fm = [], [], [], [], [], [], [], []
        for i in range(len(ds)):
            it = ds[i]
            obs = it["obs"].unsqueeze(0).to(device)                 # [1,T,3,H,W]
            act = it["action"].unsqueeze(0).to(device)
            if args.zero_actions:
                act = torch.zeros_like(act)
            o0 = obs[:, 0].permute(0, 2, 3, 1).contiguous()
            gt = obs.permute(0, 1, 3, 4, 2).contiguous()
            with torch.no_grad():
                pred = model.generate(o0, act, num_inference_steps=args.steps, noise_level=0.0, mode=args.mode)
            ml = min(pred.shape[1], gt.shape[1])
            p, g = pred[0, :ml].clamp(0, 1), gt[0, :ml]
            mse = float(((p - g) ** 2).mean())
            motion = (g - g[0:1]).abs().max(dim=-1, keepdim=True).values.max(dim=0, keepdim=True).values
            wgt = 0.1 + motion
            mmse = float(((wgt * (p - g) ** 2).sum() / wgt.sum()))
            # moving-part PSNR: only pixels whose GT changes by >MOVE_THR within +-MOVE_DT frames (same rule as the
            # tokenizer table's moving-pixel PSNR); episodes with <50 moving pixels in total are skipped
            se = ((p - g) ** 2).mean(-1)                                            # [T,H,W]
            gi = torch.arange(ml, device=g.device)
            ga, gb = g[(gi + MOVE_DT).clamp(max=ml - 1)], g[(gi - MOVE_DT).clamp(min=0)]
            mv = torch.maximum((ga - g).abs().amax(-1), (g - gb).abs().amax(-1)) > MOVE_THR
            if int(mv.sum()) >= 50:
                pm.append(float(10 * torch.log10(1.0 / (se[mv].mean() + 1e-10)))); fm.append(float(mv.float().mean()))
            mses.append(mse); mmses.append(mmse)
            psnrs.append(10 * np.log10(1.0 / (mse + 1e-10)))
            steps.append((10 * torch.log10(1.0 / (((p - g) ** 2).flatten(1).mean(1) + 1e-10))).cpu().numpy())
            if os.environ.get("NO_TRACKS") == "1":               # CoTracker unavailable: tracks
                tm = {"track_err_all": float("nan"), "track_err_moving": float("nan")}  # later, from vids
            else:
                tm = track_error(g.cpu(), p.cpu(), device)
            te_all.append(tm["track_err_all"]); te_mov.append(tm["track_err_moving"])
            if args.save_vids:
                import imageio.v2 as iio
                vd = os.path.join(PROJ, args.save_vids); os.makedirs(vd, exist_ok=True)
                for nm, v in (("gt", g), ("pred", p)):
                    iio.mimwrite(os.path.join(vd, f"{split}_{i:03d}_{nm}.mp4"),
                                 (v.cpu().numpy() * 255).astype(np.uint8), fps=10, quality=8)
            if (i + 1) % 10 == 0:
                print(f"[trk]  {split} {i+1}/{len(ds)}", flush=True)
        out[split] = dict(psnr=float(np.mean(psnrs)), mse=float(np.mean(mses)),
                          masked_mse=float(np.mean(mmses)),
                          psnr_move=float(np.mean(pm)) if pm else float("nan"), move_frac=float(np.mean(fm)) if fm else 0.0,
                          n_move=len(pm),
                          track_err_all=float(np.nanmean(te_all)),
                          track_err_moving=float(np.nanmean(te_mov)), n=len(ds))
        L = min(len(x) for x in steps); S = np.stack([x[:L] for x in steps])      # [n, T] per-step PSNR
        out[split].update(step_psnr_mean=[round(float(v), 3) for v in S.mean(0)],
                          step_psnr_std=[round(float(v), 3) for v in S.std(0)],
                          last_psnr=[round(float(v), 2) for v in S[:, -1]])
        print(f"[trk] {split}: PSNR {out[split]['psnr']:.2f}  mMSE {out[split]['masked_mse']:.5f}  "
              f"trk_all {out[split]['track_err_all']:.4f}  trk_mov {out[split]['track_err_moving']:.4f}", flush=True)

    dst = os.path.join(PROJ, "optical_flow", f"results_{args.tag}.json")

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump({"ckpt": args.ckpt, "step": str(step), **out}, open(dst, "w"), indent=1)
    print("[trk] saved", dst, "\n[trk] DONE", flush=True)


if __name__ == "__main__":
    main()

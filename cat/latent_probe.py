"""Mechanism probes on a tokenizer's offline latents (runs in-job, right after extraction).

    python tokenizer/latent_probe.py --env clothmove --latents <LAT> --tag <TAG>
Reads <LAT>/<env>_ind_train/*.npy (the exact latents the world model trains on) and the
trajectory actions; the first 80% of trajectories fit, the last 20% evaluate. Reports:

  inv_r2        linear inverse dynamics: R^2 of a_t from pooled [z_t, z_{t+1}-z_t] (ridge, lambda by
                held-out fit), mean over non-constant action dims. How linearly decodable the
                control signal is from the code; scale-free (features are standardized).
  inv_r2_dz     same from the change z_{t+1}-z_t alone.
  chan_pr       participation ratio of the channel covariance (4 = isotropic, 1 = one direction).
  dz_top10      share of |z_{t+1}-z_t|^2 energy in the top 10% latent positions (localization).
  copy_rel      E|z_{t+1}-z_t|^2 / (2 Var z): step-to-step change relative to the code's spread
                (1 = consecutive frames as different as random pairs, 0 = static code).
"""
import os, sys, glob, argparse, json
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model"))
from acwm.dataset.data_config import get_config_by_name


def _solve(A, B):                                                    # some torch builds lack CPU LAPACK
    return torch.from_numpy(np.linalg.solve(A.numpy(), B.numpy()))


def ridge_r2(Xtr, Ytr, Xte, Yte, lams=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5)):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    n = len(Xtr); nv = n // 5                                        # last 20% of train picks lambda
    A, Av = Xtr[:-nv], Xtr[-nv:]
    best, bl = -1e9, lams[0]
    for lam in lams:
        W = _solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=A.dtype), A.T @ (Ytr[:-nv] - ym))
        r = 1 - ((Av @ W + ym - Ytr[-nv:]) ** 2).sum(0) / ((Ytr[-nv:] - Ytr[-nv:].mean(0)) ** 2).sum(0)
        if r.mean() > best:
            best, bl = float(r.mean()), lam
    W = _solve(Xtr.T @ Xtr + bl * torch.eye(Xtr.shape[1], dtype=Xtr.dtype), Xtr.T @ (Ytr - ym))
    r2 = 1 - ((Xte @ W + ym - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    return float(r2.mean()), bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--latents", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_trajs", type=int, default=1000)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = get_config_by_name(a.env)
    meta = torch.load(os.path.join(cfg.root_dir, "ind_train", "metadata.pt"), weights_only=False)
    d = os.path.join(a.latents, f"{a.env}_ind_train")
    gis = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(d, "*.npy")))[:a.max_trajs]
    feats, dfeats, acts, split = [], [], [], []
    chan_cov, n_cov, top10, dz2, zvar = torch.zeros(4, 4, dtype=torch.float64), 0, [], [], []
    for k, gi in enumerate(gis):
        z = torch.from_numpy(np.load(os.path.join(d, f"{gi:05d}.npy")).astype(np.float32))  # [T,C,h,w]
        act = torch.as_tensor(np.asarray(meta[gi]["actions"]), dtype=torch.float32)
        T = min(z.shape[0] - 1, act.shape[0])
        if T < 1:
            continue
        t = torch.arange(0, T, a.stride)
        z0, z1 = z[t], z[t + 1]
        dz = z1 - z0
        pool = lambda x: F.adaptive_avg_pool2d(x, 8).flatten(1)
        feats.append(torch.cat([pool(z0), pool(dz)], 1)); dfeats.append(pool(dz))
        acts.append(act[t]); split += [k >= int(0.8 * len(gis))] * len(t)
        zc = z.permute(1, 0, 2, 3).flatten(1).double()                # [C, T*h*w]
        chan_cov += (zc - zc.mean(1, keepdim=True)) @ (zc - zc.mean(1, keepdim=True)).T; n_cov += zc.shape[1]
        e = (dz ** 2).sum(1).flatten(1)                               # [n, h*w]
        kk = max(1, e.shape[1] // 10)
        top10.append((e.topk(kk, 1).values.sum(1) / (e.sum(1) + 1e-12)).mean().item())
        dz2.append(float((dz ** 2).mean())); zvar.append(float(z.var()))
    X, Xd, Y = torch.cat(feats).double(), torch.cat(dfeats).double(), torch.cat(acts).double()
    te = torch.tensor(split)
    live = Y[~te].std(0) > 1e-8                                       # drop constant action dims
    Y = Y[:, live]
    r2, lam = ridge_r2(X[~te], Y[~te], X[te], Y[te])
    r2d, _ = ridge_r2(Xd[~te], Y[~te], Xd[te], Y[te])
    ev = torch.from_numpy(np.linalg.eigvalsh((chan_cov / n_cov).numpy())).clamp(min=0)
    res = {"event": "probe", "tag": a.tag, "env": a.env, "n_pairs": int(len(X)),
           "inv_r2": r2, "inv_r2_dz": r2d, "ridge_lambda": lam,
           "chan_pr": float(ev.sum() ** 2 / (ev ** 2).sum()), "chan_eig": ev.tolist(),
           "dz_top10": float(np.mean(top10)), "copy_rel": float(np.mean(dz2) / (2 * np.mean(zvar)))}
    print("JSONL " + json.dumps(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

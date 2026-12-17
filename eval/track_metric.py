"""Track-error metric for world-model rollouts (deformable-sensitive, unlike PSNR).

Because the conditioning frame (window frame 0) is IDENTICAL in GT and prediction, we can seed
the same query-point grid on it and track both videos with CoTracker3; the metric is the mean
L2 distance between corresponding tracks (normalized by image diagonal).

Reported:
  track_err_all    — over a uniform query grid (background mostly; low = temporally stable)
  track_err_moving — over points that move > tau px in the GT (cloth + pusher: the number
                     that actually measures deformable-object pose fidelity)
"""
import torch
import numpy as np

_MODEL = None

def _model(device):
    global _MODEL
    if _MODEL is None:
        import os
        repo, ck = os.environ.get("COTRACKER_REPO"), os.environ.get("COTRACKER_CKPT")
        if repo:   # offline: local clone of facebookresearch/co-tracker + scaled_offline.pth
            _MODEL = torch.hub.load(repo, "cotracker3_offline", source="local", pretrained=not ck)
            if ck:
                _MODEL.model.load_state_dict(torch.load(ck, map_location="cpu"))
        else:
            _MODEL = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
        _MODEL = _MODEL.to(device).eval()
    return _MODEL


@torch.no_grad()
def _track(video01, device, grid_size=16):
    """video01: [T,H,W,3] float in [0,1] -> tracks [T,N,2], vis [T,N] (queries = grid on frame 0)."""
    v = (video01.permute(0, 3, 1, 2)[None] * 255.0).to(device)      # [1,T,3,H,W], 0..255
    m = _model(device)
    tracks, vis = m(v, grid_size=grid_size)                          # [1,T,N,2], [1,T,N]
    return tracks[0], vis[0]


@torch.no_grad()
def track_error(gt01, pred01, device, grid_size=16, tau_px=3.0):
    """gt01/pred01: [T,H,W,3] in [0,1], same T, same frame 0. Returns dict of metrics."""
    T, H, W, _ = gt01.shape
    diag = float(np.hypot(H, W))
    tg, vg = _track(gt01, device, grid_size)
    tp, _ = _track(pred01, device, grid_size)
    err = (tg - tp).norm(dim=-1)                                     # [T,N] px
    # weight by GT visibility so occluded GT points don't pollute the metric
    w = (vg > 0.5).float()
    err_all = float((err * w).sum() / (w.sum() + 1e-8)) / diag
    # moving points: displacement of the GT track from its query position exceeds tau at any time
    disp = (tg - tg[0:1]).norm(dim=-1)                               # [T,N]
    moving = (disp.max(dim=0).values > tau_px)                       # [N]
    if moving.any():
        wm = w[:, moving]
        err_mov = float((err[:, moving] * wm).sum() / (wm.sum() + 1e-8)) / diag
        n_mov = int(moving.sum())
    else:
        err_mov, n_mov = float("nan"), 0
    return {"track_err_all": err_all, "track_err_moving": err_mov, "n_moving": n_mov}

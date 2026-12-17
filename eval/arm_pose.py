"""Robot-arm pose error on saved GT/pred rollout pairs (eval_wm_tracks.py --save_vids).
Segment the white arm (bright, low saturation; a 3x3 opening removes the thin floor grid; largest component plus nearby
parts), then average the GT-vs-prediction mask-centroid distance over predicted frames, normalized by the image diagonal.
  python eval/arm_pose.py --vids runs/<run>/vids --out runs/<run>/optical_flow/results_armpose_<tag>.json
"""
import argparse, glob, json, os
import numpy as np, cv2, imageio.v2 as iio
def arm_mask(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV); s = hsv[..., 1] / 255.; v = hsv[..., 2] / 255.
    m = ((v > 0.42) & (s < 0.3)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return None
    areas = st[1:, cv2.CC_STAT_AREA]; k = 1 + np.argmax(areas)
    core = (lab == k).astype(np.uint8); near = cv2.dilate(core, np.ones((15, 15), np.uint8)); keep = core.astype(bool)
    for j in range(1, n):
        if j != k and areas[j - 1] >= 20 and near[lab == j].any(): keep |= lab == j
    return keep if keep.sum() >= 50 else None
def cen(m):
    ys, xs = np.nonzero(m); return np.array([ys.mean(), xs.mean()])
ap = argparse.ArgumentParser(); ap.add_argument("--vids", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
per = []
for gp in sorted(glob.glob(os.path.join(a.vids, "**/ind_test_*_gt.mp4"), recursive=True)):
    pp = gp.replace("_gt.mp4", "_pred.mp4")
    if not os.path.exists(pp): continue
    G = iio.mimread(gp, memtest=False); P = iio.mimread(pp, memtest=False); T = min(len(G), len(P))
    diag = float(np.hypot(*G[0].shape[:2])); e = []
    for t in range(1, T):
        mg, mp = arm_mask(np.asarray(G[t])[..., :3]), arm_mask(np.asarray(P[t])[..., :3])
        if mg is not None and mp is not None: e.append(np.linalg.norm(cen(mg) - cen(mp)) / diag)
    if e: per.append(float(np.mean(e)))
res = {"n": len(per), "pose_err": float(np.mean(per)) if per else None, "pose_err_x1e3": float(np.mean(per)) * 1e3 if per else None}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1); print("[armpose]", res)

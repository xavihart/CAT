"""Physics-quantity metrics on saved GT/pred rollout pairs (from eval_wm_tracks --save_vids).

Per env, HSV color segmentation of the physically meaningful content, then:
  - conservation_err : relative error of a conserved quantity (water/sand pixel mass, rope length,
                       object count) between pred and GT, averaged over frames
  - pose_err         : object position error (centroid / fingertip / Chamfer), normalized by image
                       diagonal, averaged over frames and objects
GT-vs-GT is identically 0 by construction. Usage:
  python eval/phys_metrics.py --env pour_water [--vids runs/<run>/vids]
  python eval/phys_metrics.py --env pour_water --calib   # write mask overlay PNGs only
"""
import os, sys, glob, json, argparse
import numpy as np
import imageio.v2 as iio

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))


def rgb2hsv(img):                                        # [H,W,3] uint8 -> H,S,V in [0,1]
    x = img.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-8
    h = np.zeros_like(mx)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, h)
    h = np.where(mx == g, (b - r) / d + 2, h)
    h = np.where(mx == b, (r - g) / d + 4, h)
    return h / 6.0, d / (mx + 1e-8), mx


def hue_mask(img, h_lo, h_hi, s_min=0.3, v_min=0.3, v_max=1.01):
    h, s, v = rgb2hsv(img)
    hm = (h >= h_lo) & (h <= h_hi) if h_lo <= h_hi else (h >= h_lo) | (h <= h_hi)
    return hm & (s >= s_min) & (v >= v_min) & (v <= v_max)


def largest_cc(mask):
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def centroid(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 5:
        return None
    return np.array([ys.mean(), xs.mean()])


def chamfer(m1, m2, cap=1500):
    from scipy.spatial import cKDTree
    p1 = np.stack(np.nonzero(m1), 1).astype(np.float32)
    p2 = np.stack(np.nonzero(m2), 1).astype(np.float32)
    if len(p1) < 5 or len(p2) < 5:
        return None
    rng = np.random.RandomState(0)
    if len(p1) > cap: p1 = p1[rng.choice(len(p1), cap, replace=False)]
    if len(p2) > cap: p2 = p2[rng.choice(len(p2), cap, replace=False)]
    d12 = cKDTree(p2).query(p1)[0].mean()
    d21 = cKDTree(p1).query(p2)[0].mean()
    return (d12 + d21) / 2


# ── per-env analyzers: frame_gt, frame_pred -> (conservation contribution, pose contribution) ────
def _cons_rel(a_gt, a_pred, min_gt=50):
    if a_gt < min_gt:                                    # degenerate GT mask (occluded/tiny) — skip
        return None
    return abs(a_pred - a_gt) / abs(a_gt)

PW_SMIN = 0.25   # pour_water saturation threshold; CT2 SD-VAE models desaturate water ->
                 # use --pw_smin 0.06 there so the metric discriminates instead of saturating at ~1
def masks_pour_water(f):   return {"water": hue_mask(f, 0.50, 0.68, PW_SMIN, 0.4)}
def masks_push_sand(f):    return {"sand": hue_mask(f, 0.45, 0.62, 0.25, 0.4)}
def masks_push_rope(f):    return {"rope": hue_mask(f, 0.52, 0.80, 0.12, 0.35, 0.98)}
def masks_clothmove(f):    return {"cloth": hue_mask(f, 0.01, 0.11, 0.35, 0.4)}
def masks_push_cube(f):
    h, s, v = rgb2hsv(f)
    ball = (s < 0.08) & (v > 0.65) & (v < 0.93)
    ball[:5, :] = ball[-5:, :] = ball[:, :5] = ball[:, -5:] = False   # image border is grey too
    return {"cyan": hue_mask(f, 0.44, 0.55, 0.25, 0.5), "green": hue_mask(f, 0.30, 0.43, 0.25, 0.4),
            "magenta": hue_mask(f, 0.80, 0.95, 0.25, 0.5), "ball": largest_cc(ball)}
def masks_stack_cube(f):
    return {"yellow": largest_cc(hue_mask(f, 0.10, 0.20, 0.45, 0.4)),
            "green": largest_cc(hue_mask(f, 0.28, 0.42, 0.45, 0.15))}
def masks_reacher(f):
    return {"yellow": hue_mask(f, 0.09, 0.19, 0.45, 0.4), "blue": hue_mask(f, 0.52, 0.68, 0.45, 0.4)}

MASK_FN = {"pour_water": masks_pour_water, "push_sand": masks_push_sand, "push_rope": masks_push_rope,
           "clothmove": masks_clothmove, "push_cube": masks_push_cube, "stack_cube": masks_stack_cube,
           "reacher": masks_reacher}


def frame_metrics(env, fg, fp, diag):
    mg, mp = MASK_FN[env](fg), MASK_FN[env](fp)
    cons, pose = [], []
    if env in ("pour_water", "push_sand"):                     # mass conservation + transport
        k = list(mg)[0]
        cons.append(_cons_rel(mg[k].sum(), mp[k].sum()))
        cg, cp = centroid(mg[k]), centroid(mp[k])
        if cg is not None and cp is not None:
            pose.append(np.linalg.norm(cg - cp) / diag)
    elif env == "push_rope":                                    # length conservation + shape
        cons.append(_cons_rel(mg["rope"].sum(), mp["rope"].sum()))
        ch = chamfer(mg["rope"], mp["rope"])
        if ch is not None:
            pose.append(ch / diag)
    elif env == "clothmove":                                    # area conservation + position
        cons.append(_cons_rel(mg["cloth"].sum(), mp["cloth"].sum()))
        cg, cp = centroid(mg["cloth"]), centroid(mp["cloth"])
        if cg is not None and cp is not None:
            pose.append(np.linalg.norm(cg - cp) / diag)
    elif env in ("push_cube", "stack_cube"):                    # object permanence + pose
        ng = sum(m.sum() > 40 for m in mg.values()); npd = sum(m.sum() > 40 for m in mp.values())
        cons.append(abs(ng - npd) / max(ng, 1))
        for k in mg:
            cg, cp = centroid(mg[k]), centroid(mp[k])
            if cg is not None and cp is not None:
                pose.append(np.linalg.norm(cg - cp) / diag)
    elif env == "reacher":                                      # fingertip (articulation) error
        def tip(m):
            cb = centroid(m["blue"])
            ys, xs = np.nonzero(m["yellow"])
            if cb is None or len(ys) < 5:
                return None
            pts = np.stack([ys, xs], 1).astype(np.float32)
            return pts[np.argmax(((pts - cb) ** 2).sum(1))]
        tg, tp = tip(mg), tip(mp)
        cons.append(_cons_rel(mg["yellow"].sum() + mg["blue"].sum(),
                              mp["yellow"].sum() + mp["blue"].sum()))
        if tg is not None and tp is not None:
            pose.append(np.linalg.norm(tg - tp) / diag)
    return [c for c in cons if c is not None], pose


def overlay(img, masks, path):
    out = img.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for i, (k, m) in enumerate(masks.items()):
        out[m] = 0.5 * out[m] + 0.5 * np.array(colors[i % 4])
    iio.imwrite(path, out.astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--vids", default=None)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pw_smin", type=float, default=None)
    args = ap.parse_args()
    if args.pw_smin is not None:
        global PW_SMIN
        PW_SMIN = args.pw_smin
    vd = os.path.join(PROJ, args.vids or f"optical_flow/rebuttal_vids/{args.env}")
    if args.env not in MASK_FN:
        print(f"[phys] no analyzer for {args.env} (skipped by design)"); return

    if args.calib:
        od = os.path.join(PROJ, "optical_flow/phys_calib/overlays"); os.makedirs(od, exist_ok=True)
        for split in ("ind_test", "ood_test"):
            g = sorted(glob.glob(os.path.join(vd, f"{split}_*_gt.mp4")))
            if not g: continue
            fr = iio.get_reader(g[0]).get_data(0)
            overlay(fr, MASK_FN[args.env](fr), os.path.join(od, f"{args.env}_{split}.png"))
            print("[phys] overlay ->", f"{args.env}_{split}.png")
        return

    out = {}
    for split in ("ind_test", "ood_test"):
        gts = sorted(glob.glob(os.path.join(vd, f"{split}_*_gt.mp4")))
        cons_t, pose_t, n = [], [], 0
        for gp in gts:
            pp = gp.replace("_gt.mp4", "_pred.mp4")
            if not os.path.exists(pp): continue
            def read_vid(p, cap=200):                            # bounded read (imageio readers can
                r = iio.get_reader(p); fs = []                   # report inf frames -> list() OOMs)
                for j, f in enumerate(r):
                    if j >= cap: break
                    fs.append(f)
                r.close(); return fs
            G, P = read_vid(gp), read_vid(pp)
            T = min(len(G), len(P))
            diag = float(np.hypot(*G[0].shape[:2]))
            cs, ps = [], []
            for t in range(1, T):                                # skip shared frame 0
                c, p = frame_metrics(args.env, G[t], P[t], diag)
                cs += c; ps += p
            if cs: cons_t.append(float(np.mean(cs)))
            if ps: pose_t.append(float(np.mean(ps)))
            n += 1
        out[split] = {"conservation_err": float(np.mean(cons_t)) if cons_t else None,
                      "pose_err": float(np.mean(pose_t)) if pose_t else None, "n": n}
        print(f"[phys] {args.env} {split}: cons {out[split]['conservation_err']}  "
              f"pose {out[split]['pose_err']}  (n={n})", flush=True)
    dst = os.path.join(PROJ, "optical_flow", f"results_phys_{args.tag or args.env}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump({"env": args.env, **out}, open(dst, "w"), indent=1)
    print("[phys] saved", dst)


if __name__ == "__main__":
    main()

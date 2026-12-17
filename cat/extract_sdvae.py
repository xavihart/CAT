"""Offline SD-VAE per-frame latents for every frame of every video in an ACWM split.
Each frame o_t -> SD-VAE latent z_t [4,30,30] (scaled 0.18215). Saved [T,4,30,30] fp16 per video,
frame-aligned (z_t <-> frame t). Shardable for SLURM array (--shard k --num_shards N).
"""
import os, sys, json, argparse, time
import numpy as np
import torch

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))
ACWM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model")
sys.path.insert(0, ACWM)
os.environ.setdefault("ACWM_DATA_ROOT", os.path.join(PROJ, "data"))
from acwm.dataset.dataset import RoboticsDatasetWrapper
from diffusers import AutoencoderKL

SCALE = 0.18215


@torch.no_grad()
def encode_video(vae, frames_u8, device, bs=32):
    """frames_u8 [T,3,H,W] uint8 -> latents [T,4,H/8,W/8] fp16 (cpu)."""
    x = frames_u8.float() / 127.5 - 1.0                       # [-1,1]
    outs = []
    for i in range(0, x.shape[0], bs):
        lat = vae.encode(x[i:i+bs].to(device)).latent_dist.mean * SCALE   # use mean (deterministic)
        outs.append(lat.cpu())
    return torch.cat(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="push_cube")
    ap.add_argument("--split", required=True)                 # ind_train | ind_test | ood_test
    ap.add_argument("--out", default=os.path.join(PROJ, "sdvae_ar/latents"))
    ap.add_argument("--vae_ckpt", default=None,
                    help="optional fine-tuned VAE ckpt (.pt with 'vae' state_dict, e.g. runs/tok/best.pt)")
    ap.add_argument("--rescale", default="1.0",
                    help="multiply latents by this (re-standardize shrunken fine-tuned latents), "
                         "or a whitening json from measure_whiten.py")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    device = "cuda"
    out_dir = os.path.join(args.out, f"{args.env}_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    ds = RoboticsDatasetWrapper.get_dataset(args.env, split=args.split, max_trajs=None)
    meta = ds.full_metadata
    idxs = list(range(args.shard, len(meta), args.num_shards))
    print(f"[sdvae] {args.env}/{args.split}: {len(meta)} trajs; shard {args.shard}/{args.num_shards} -> {len(idxs)}", flush=True)

    vae = AutoencoderKL.from_pretrained(os.environ.get("SDVAE_PATH", "stabilityai/sd-vae-ft-mse")).to(device).eval()
    if args.vae_ckpt:
        ck = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
        vae.load_state_dict(ck["vae"] if "vae" in ck else ck)
        print(f"[sdvae] loaded fine-tuned VAE from {args.vae_ckpt} (step {ck.get('step','?')})", flush=True)

    manifest = []
    t0 = time.time()
    for n, gi in enumerate(idxs):
        entry = meta[gi]
        frames = ds._load_video(entry["video_path"])          # [T,3,H,W] uint8
        if frames.shape[0] < 1:
            print(f"[sdvae] skip {gi}", flush=True); continue
        lat = encode_video(vae, frames, device)               # [T,4,30,30]
        if args.rescale.endswith(".json"):
            a = json.load(open(args.rescale))
            mu, W = torch.tensor(a["mu"]).view(1, -1, 1, 1), torch.tensor(a["W"])
            lat = torch.einsum("ij,njhw->nihw", W, lat.float() - mu)
        elif float(args.rescale) != 1.0:
            lat = lat * float(args.rescale)
        np.save(os.path.join(out_dir, f"{gi:05d}.npy"), lat.numpy().astype(np.float16))
        manifest.append({"idx": gi, "video_path": entry["video_path"], "T": int(frames.shape[0]),
                         "latent_shape": list(lat.shape)})
        if (n + 1) % 100 == 0:
            r = (n + 1) / (time.time() - t0)
            print(f"[sdvae]   {n+1}/{len(idxs)} ({r:.1f}/s eta {(len(idxs)-n-1)/r/60:.1f}m)", flush=True)

    with open(os.path.join(out_dir, f"manifest_shard{args.shard}.json"), "w") as f:
        json.dump(manifest, f)
    print(f"[sdvae] shard {args.shard} DONE: {len(manifest)} trajs in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()

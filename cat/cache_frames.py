"""Pre-decode every video of an ACWM split to uint8 [T,3,H,W] .npy at the dataset's obs_shape.
Read back by BaseRoboticsDataset._load_video when ACWM_FRAME_CACHE is set; frames are bit-identical
to the cv2 decode path (they are produced by it).
Usage: python tokenizer/cache_frames.py --env clothmove --split ind_train --out $ACWM_FRAME_CACHE
"""
import os, sys, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "world_model"))
os.environ.pop("ACWM_FRAME_CACHE", None)          # always decode from mp4 here
from acwm.dataset.dataset import RoboticsDatasetWrapper

_DS = None


def _one(args):
    env, split, rel, dst = args
    global _DS
    if _DS is None:
        _DS = RoboticsDatasetWrapper.get_dataset(env, split=split, max_trajs=None, seq_len=1)
    if os.path.exists(dst):
        return 0
    v = _DS._load_video(rel).numpy()
    np.save(dst + ".tmp.npy", v); os.replace(dst + ".tmp.npy", dst)
    return v.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    ds = RoboticsDatasetWrapper.get_dataset(a.env, split=a.split, max_trajs=None, seq_len=1)
    name = ds.config.name
    jobs = []
    for e in ds.full_metadata:
        dst = os.path.join(a.out, name, a.split, os.path.splitext(e["video_path"])[0] + ".npy")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        jobs.append((a.env, a.split, e["video_path"], dst))
    with ProcessPoolExecutor(a.procs) as ex:
        n = sum(ex.map(_one, jobs, chunksize=8))
    print(f"[cache] {a.env}/{a.split}: {len(jobs)} videos, {n} new frames -> {a.out}/{name}/{a.split}", flush=True)


if __name__ == "__main__":
    main()

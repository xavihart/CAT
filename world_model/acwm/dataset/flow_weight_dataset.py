"""FlowWeightDataset: wraps a BaseRoboticsDataset and attaches per-window flow-magnitude weight
maps at the Wan-VAE latent grid, for flow-weighted diffusion losses.

Per trajectory, `<flow_w_dir>/{gi:05d}.npy` holds mag30 [T-1,30,30] fp16 (RAFT magnitude,
8x max-pooled; see optical_flow/derive_latent_weights.py). flow file index gi = position in the
FULL split metadata (extraction ran with max_trajs=None) — so the base dataset must not subsample
trajectories (train_size >= n_trajs), which holds for our configs.

Window (start s, seq_len 37) -> latent frames T_lat=10 (Wan tcr=4):
  latent j>=1 covers pixel frames s+4j-3..s+4j; motion INTO them = flows s+4j-4..s+4j-1
  -> weight[j] = max over those transitions. latent 0 = conditioning frame -> weight 0
  (the loss floor keeps a small gradient there).
Returns base item + 'flow_w': [T_lat, 30, 30] float32.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class FlowWeightDataset(Dataset):
    def __init__(self, base, flow_w_dir, tcr=4):
        self.base = base
        self.dir = flow_w_dir
        self.tcr = tcr
        self._cache = {}
        n_missing = 0
        for gi, _ in base.indices[:64]:
            if not os.path.exists(os.path.join(self.dir, f"{gi:05d}.npy")):
                n_missing += 1
        print(f"[flow-w] wrapping {len(base)} windows; dir={flow_w_dir} (missing in probe: {n_missing})", flush=True)

    def __len__(self):
        return len(self.base)

    def _mag(self, gi):
        if gi not in self._cache:
            self._cache[gi] = np.load(os.path.join(self.dir, f"{gi:05d}.npy")).astype(np.float32)
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[gi]

    def __getitem__(self, i):
        item = self.base[i]
        gi, s = self.base.indices[i]
        seq_len = item["obs"].shape[0]
        T_lat = (seq_len - 1) // self.tcr + 1
        mag = self._mag(gi)                                     # [T-1,30,30]
        w = np.zeros((T_lat, mag.shape[1], mag.shape[2]), np.float32)
        for j in range(1, T_lat):
            lo = s + self.tcr * j - self.tcr
            hi = min(s + self.tcr * j, mag.shape[0])
            if lo < hi:
                w[j] = mag[lo:hi].max(axis=0)
        item["flow_w"] = torch.from_numpy(w)
        return item

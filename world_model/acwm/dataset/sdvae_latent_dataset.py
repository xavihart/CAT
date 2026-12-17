"""Offline SD-VAE latent dataset for the AR DiT-S (per-frame latents + optional DINO-flow target).

Loads, per trajectory (indexed by position in full metadata, matching the offline .npy files):
  latents  sdvae_ar/latents/<env>_<split>/{gi}.npy   [T,4,30,30] fp16   (z_t <-> frame t)
  actions  from metadata[gi]['actions']              [T,A]
  dino_flow sdvae_ar/dino_flow/<env>_<split>/{gi}.npy [T-1,15,15,768]    (align target; optional)
Windows are sliding [start:start+seq_len]. __getitem__ returns:
  latent [L,30,30,4] (DiT layout), action [L,A], flow_dino [L-1,15,15,768] (if enabled).
"""
import os, glob
import numpy as np
import torch
from torch.utils.data import Dataset

PROJ = os.environ.get("WMVAE_PROJ", os.path.abspath("runs"))


class SDVAELatentDataset(Dataset):
    def __init__(self, env, split, seq_len,
                 latent_root=os.path.join(PROJ, "sdvae_ar/latents"),
                 flow_dino_root=os.path.join(PROJ, "sdvae_ar/dino_flow"),
                 meta_path=None, use_flow_dino=False, max_trajs=None):
        self.seq_len = seq_len
        self.use_flow_dino = use_flow_dino
        self.latent_dir = os.path.join(latent_root, f"{env}_{split}")
        self.flow_dir = os.path.join(flow_dino_root, f"{env}_{split}")
        if meta_path is None:
            from acwm.dataset.data_config import get_config_by_name
            cfg = get_config_by_name(env)
            meta_path = os.path.join(cfg.root_dir, split, "metadata.pt")
        self.meta = torch.load(meta_path, weights_only=False)

        # trajectories that actually have a latent file
        avail = {int(os.path.splitext(os.path.basename(f))[0])
                 for f in glob.glob(os.path.join(self.latent_dir, "*.npy"))}
        gis = sorted(g for g in range(len(self.meta)) if g in avail)
        if max_trajs:
            gis = gis[:max_trajs]
        # build sliding windows (gi, start)
        self.windows = []
        n_short = 0
        for gi in gis:
            T = int(self.meta[gi].get("length", self.meta[gi]["actions"].shape[0]))
            # metadata can overstate the episode length (robot_arm has a few early-terminated
            # episodes: latent file 38-61 frames vs metadata 64). Clamp to the real latent length
            # or windows slice past the end and crash collate with ragged shapes.
            T_lat = np.load(os.path.join(self.latent_dir, f"{gi:05d}.npy"), mmap_mode="r").shape[0]
            if T_lat < T:
                n_short += 1
                T = T_lat
            if T < seq_len:
                continue
            for s in range(0, max(1, T - seq_len + 1)):
                self.windows.append((gi, s))
        if n_short:
            print(f"[sdvae-ds] {env}/{split}: clamped {n_short} trajs shorter than metadata", flush=True)
        self._cache = {}
        print(f"[sdvae-ds] {env}/{split}: {len(gis)} trajs -> {len(self.windows)} windows "
              f"(seq_len {seq_len}, flow_dino={use_flow_dino})", flush=True)

    def __len__(self):
        return len(self.windows)

    def _lat(self, gi):
        if gi not in self._cache:
            self._cache[gi] = np.load(os.path.join(self.latent_dir, f"{gi:05d}.npy"))  # [T,4,30,30]
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[gi]

    def __getitem__(self, i):
        gi, s = self.windows[i]
        L = self.seq_len
        lat = self._lat(gi)[s:s + L].astype(np.float32)                # [L,4,30,30]
        lat = torch.from_numpy(lat).permute(0, 2, 3, 1).contiguous()   # [L,30,30,4] (DiT layout)
        act = torch.as_tensor(np.asarray(self.meta[gi]["actions"][s:s + L]), dtype=torch.float32)  # [<=L,A]
        if act.shape[0] < L:
            # some envs (e.g. clothmove) store T-1 actions for T frames; the last frame's action is
            # unused by the loss (trainer zeroes it), so zero-pad to keep window shapes collatable.
            act = torch.cat([act, torch.zeros(L - act.shape[0], act.shape[1])], dim=0)
        out = {"latent": lat, "action": act}
        if self.use_flow_dino:
            fd = np.load(os.path.join(self.flow_dir, f"{gi:05d}.npy"))[s:s + L - 1].astype(np.float32)
            out["flow_dino"] = torch.from_numpy(fd)                     # [L-1,15,15,768]
        return out

"""Download released checkpoints.
  python scripts/download_ckpts.py                       # everything (~30 GB)
  python scripts/download_ckpts.py --method cat --env robot_arm
"""
import argparse
from huggingface_hub import snapshot_download
HF_REPO = "ANONYMOUS/CAT"          # filled in at release time
ap = argparse.ArgumentParser()
ap.add_argument("--method", default="*", help="sdvae | recon | dino | cat | *")
ap.add_argument("--env", default="*", help="robot_arm | clothmove | pour_water | push_rope | push_sand | *")
ap.add_argument("--out", default="checkpoints")
a = ap.parse_args()
p = snapshot_download(HF_REPO, local_dir=a.out, allow_patterns=[f"{a.method}_{a.env}/*"])
print("downloaded to", p)

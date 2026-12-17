"""Derive a per-arm WM config from an env's base config: only the tokenizer-dependent fields
(vae_config, latent_root) and bookkeeping (run_name, steps, seed) change, exactly as between the
original A/B configs.

python scripts/make_cfg.py --base world_model/configs/envs/clothmove_sdvae_anorm.yaml --out cfg.yaml \
    --run_name X [--vae_ckpt best.pt --rescale 4.96] --latent_root DIR [--steps N --seed S ...]
"""
import argparse, yaml

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--run_name", required=True)
ap.add_argument("--latent_root", required=True)
ap.add_argument("--vae_ckpt", default=None)          # None = stock SD-VAE
ap.add_argument("--rescale", default="1.0")        # float, or a whitening json
ap.add_argument("--steps", type=int, default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--batch_size", type=int, default=None)
ap.add_argument("--num_workers", type=int, default=None)
ap.add_argument("--val_freq", type=int, default=None)
ap.add_argument("--ckpt_freq", type=int, default=None)
a = ap.parse_args()

c = yaml.safe_load(open(a.base))
r = a.rescale if a.rescale.endswith(".json") else float(a.rescale)
c["model_config"]["vae_config"] = [a.vae_ckpt, r] if (a.vae_ckpt or r != 1.0) else []
c["dataset"]["latent_root"] = a.latent_root
c["wandb"]["run_name"] = a.run_name
t = c["training"]
t["seed"] = a.seed
for k, v in (("total_steps", a.steps), ("batch_size", a.batch_size), ("num_workers", a.num_workers),
             ("val_freq", a.val_freq), ("checkpoint_freq", a.ckpt_freq)):
    if v is not None:
        t[k] = v
yaml.safe_dump(c, open(a.out, "w"), sort_keys=False)
print(f"[make_cfg] {a.out}: vae={c['model_config']['vae_config']} latents={a.latent_root} "
      f"steps={t['total_steps']} seed={a.seed}")

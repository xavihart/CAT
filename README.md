<div align="center">

# Control-Aware Tokenization for Video World Models of Physical Interaction

**CAT** adapts the image tokenizer of a latent video world model so that its latents are easy to predict under actions.

[**Paper (arXiv:2612.28335)**](https://arxiv.org/abs/2612.28335) &nbsp;|&nbsp; [**Project Page**](https://xavihart.github.io/CAT/) &nbsp;|&nbsp; [**Checkpoints**](#checkpoints) &nbsp;|&nbsp; [**Citation**](#citation)

<img src="assets/teaser.png" width="95%">

</div>

---

## TL;DR

**We train a dynamics-aware tokenizer to adapt to each subcategory of physical dynamics.**

Latent video world models predict the future in the latent space of an image autoencoder, which is usually pretrained for
reconstruction and kept frozen. We ask whether a code that reconstructs frames well also makes their evolution under an
action easy to predict, and find that it does not:

- **CAT** fine-tunes the autoencoder with an **action-conditioned latent prediction** objective plus **SIGReg**, then
  **refits the decoder** with the encoder frozen to restore image quality, and applies a **channel-wise latent normalization**.
- Under a controlled protocol (same diffusion world model, data, training budget, latent scale, and decoder training),
  the tokenizer that reconstructs best is **not** the one that predicts best.
- On five ACWM-Phys environments, domain adaptation raises robot-arm rollout PSNR from **32.8 → 41.0 dB**, and CAT adds a
  further **+1.3 dB** over a budget-matched reconstruction-only tokenizer, with smaller but consistent gains on cloth and
  rope and parity on the fluid and granular scenes.

## Method

<div align="center"><img src="assets/pipeline.png" width="95%"></div>

| Stage | What is trained | Loss |
|---|---|---|
| 1. Tokenizer adaptation (15k steps) | SD-VAE encoder + decoder, latent predictor $P_\phi$ | reconstruction + $w_p\lVert P_\phi(z_t, a_t) - z_{t+1}\rVert^2$ + $\lambda\,$SIGReg ($w_p{=}1$, $\lambda{=}0.1$) |
| 2. Decoder refinement (12k steps) | decoder only (encoder frozen) | L1 + LPIPS |
| 3. Latent normalization | — | channel ZCA map fit on training frames |
| 4. World model (60k steps) | ACWM-DiT-S (216M), identical for every tokenizer | flow matching, per-frame noise levels |

## Results

Open-loop rollouts from one clean frame under ground-truth actions (IND test set, three seeds). Only the tokenizer differs.

<div align="center"><img src="assets/rollouts.png" width="95%"></div>

**Rollout PSNR (dB)**

| Tokenizer | pour water | cloth move | robot arm | push rope | push sand |
|---|:-:|:-:|:-:|:-:|:-:|
| original SD-VAE | 26.36 | 27.76 | 32.77 | 34.46 | 34.32 |
| recon | 28.79 | 28.20 | 41.12 | 41.33 | 37.23 |
| recon + dec. ref. (budget-matched) | 28.84 | 28.26 | 41.00 | 41.48 | 37.74 |
| recon + DINO align (VA-VAE-style) | 28.51 | 28.10 | 39.42 | 41.59 | **37.79** |
| **CAT (ours)** | **28.91** | **28.61** | **42.31** | **41.73** | 37.74 |

See the paper for moving-part PSNR, object pose error, and action sensitivity.

---

## Installation

```bash
git clone https://github.com/xavihart/CAT.git cat && cd cat
conda create -n cat python=3.10 -y && conda activate cat
pip install -r requirements.txt
pip install flash-attn --no-build-isolation      # optional, faster world-model training
```

Tested with PyTorch 2.4+ on a single H100 / GB300 GPU per run.

## Data

The five environments come from the [ACWM-Phys](https://huggingface.co/datasets/t1an/ACWM-Phys) benchmark:

```bash
bash scripts/download_data.sh                    # -> data/  (override with ACWM_DATA_ROOT)
```

| Environment | Regime | Action |
|---|---|---|
| `robot_arm` | articulated kinematics | joint-space increments of a 7-DoF arm |
| `clothmove` | deformable | per-step 3-D displacement of two pickers + grasp flag |
| `push_rope` | deformable | absolute planar pusher position |
| `pour_water` | fluid | per-step increments of cup position and tilt |
| `push_sand` | granular | absolute pusher pose (frames resized 240×400 → 240×240) |

## Checkpoints

We release, for every environment, the tokenizer and the world model of each method (seed 0):

| Method | `METHOD` | Files |
|---|---|---|
| original SD-VAE | `sdvae` | `wm.pt`, `wm.yaml` |
| recon + dec. ref. | `recon` | `tokenizer.pt`, `whiten.json`, `wm.pt`, `wm.yaml` |
| recon + DINO align | `dino` | `tokenizer.pt`, `whiten.json`, `wm.pt`, `wm.yaml` |
| **CAT** | `cat` | `tokenizer.pt`, `whiten.json`, `wm.pt`, `wm.yaml` |

```bash
python scripts/download_ckpts.py --method cat --env robot_arm     # or omit flags for everything
```

`tokenizer.pt` is a drop-in SD-VAE (`diffusers.AutoencoderKL`) state dict:

```python
import torch, json
from diffusers import AutoencoderKL
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
vae.load_state_dict(torch.load("checkpoints/cat_robot_arm/tokenizer.pt")["vae"])
w = {k: torch.tensor(v) for k, v in json.load(open("checkpoints/cat_robot_arm/whiten.json")).items() if k in ("mu", "W", "Winv")}
z = vae.encode(x).latent_dist.mean * vae.config.scaling_factor                 # x in [-1, 1], [N,3,H,W]
z = torch.einsum("ij,njhw->nihw", w["W"], z - w["mu"].view(1, -1, 1, 1))       # normalized latent seen by the world model
```

## Evaluation

```bash
ENV_NAME=robot_arm METHOD=cat bash scripts/eval_released.sh        # downloads the checkpoint if needed
```

Protocol: 50 IND test trajectories, one window per trajectory from the middle half (fixed seed), 50 denoising steps,
ground-truth actions. Writes PSNR / moving-part PSNR / per-step curves to `runs/released_<method>_<env>/optical_flow/results_*.json`
and the rollout videos (GT | prediction) to `runs/released_<method>_<env>/vids/`.

## Training

One command runs the full pipeline for one tokenizer and environment: tokenizer adaptation → decoder refinement →
latent normalization → latent extraction → world model → evaluation.

```bash
ENV_NAME=robot_arm METHOD=cat   bash scripts/run.sh     # CAT
ENV_NAME=robot_arm METHOD=recon bash scripts/run.sh     # recon + dec. ref. (budget-matched control)
ENV_NAME=robot_arm METHOD=sdvae bash scripts/run.sh     # original SD-VAE
ENV_NAME=robot_arm METHOD=dino  DINO_PATH=<dinov2_vitb14.safetensors> bash scripts/run.sh
```

| Option | Default | |
|---|---|---|
| `SEED` | 0 | the paper averages seeds 0, 1, 2 |
| `GPU` | 0 | each run uses one GPU |
| `FT_STEPS` / `WM_STEPS` | 15000 / 60000 | tokenizer / world-model steps |
| `STAGE` | `all` | `tokenizer`, `wm`, or `eval` to run a single stage |
| `VAE_CKPT`, `WHITEN` | — | start from a released tokenizer and skip stage 1 |
| `OUT` | `runs/<method>_<env>_s<seed>` | output directory |

Individual stages can also be run directly:

```bash
python cat/finetune_sdvae_lewm.py --env robot_arm --sigreg 0.1 --dec_steps 12000 --steps 15000 --out runs/tok   # stage 1 + 2
python cat/measure_whiten.py robot_arm runs/tok/best.pt runs/tok/whiten.json                                   # stage 3
python cat/extract_sdvae.py --env robot_arm --split ind_train --vae_ckpt runs/tok/best.pt --rescale runs/tok/whiten.json --out runs/lat
```

## Repository layout

```
cat/            tokenizer adaptation (finetune_sdvae_lewm.py), latent normalization, latent extraction, probes
world_model/    ACWM-DiT world model (training, sampling, data loading) with an SD-VAE tokenizer interface
eval/           rollout evaluation (PSNR, moving-part PSNR, zero-action gap) and object-pose metrics
scripts/        end-to-end pipeline, data / checkpoint download, evaluation of released checkpoints
assets/         figures
```

## Acknowledgements

The world model and data loading build on ACWM-Phys. `world_model/acwm/model/wan_base/` contains code from Wan2.1
(Apache-2.0, copyright The Alibaba Wan Team Authors). The tokenizer is initialized from
[`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse); the prediction + SIGReg objective follows LeJEPA / LeWM.

## License

Code is released under the [MIT License](LICENSE). `world_model/acwm/model/wan_base/` is derived from Wan2.1 and
remains under Apache-2.0. Released checkpoints are fine-tuned from `stabilityai/sd-vae-ft-mse` (MIT).

## Citation

```bibtex
@article{xue2026cat,
  title   = {Control-Aware Tokenization for Video World Models of Physical Interaction},
  author  = {Xue, Haotian and Moukheiber, Lama and Chen, Yongxin},
  journal = {arXiv preprint arXiv:2612.28335},
  year    = {2026}
}
```

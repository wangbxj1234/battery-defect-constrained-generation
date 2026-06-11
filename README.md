# Battery Defect Constrained Generation

FLUX Kontext reference-conditioned defect inpainting and **defect-placement augmentation** on CoatingVision battery coating images.

## Approach A (production run)

**Run:** `data/generated/flux_kontext_augmented_n36x5_realism` — 36 clean images × 5 variants = **180 labeled defects**.

- FLUX.1-Kontext-dev (12B) + Prompt Optimization Agent + LPIPS selection / realism gate
- MVTec-compatible images, masks, and YOLO labels under `p0/` `p1/` `p2/`
- Full provenance in `manifest.json`

**Deliverables:** see [`deliverables/APPROACH_A.md`](deliverables/APPROACH_A.md)

| Artifact | Path |
|----------|------|
| Dataset | `data/generated/flux_kontext_augmented_n36x5_realism/` |
| Slides | `reports/augmentation/full_agent_slides_zh.pdf` |
| Effect figures | `reports/augmentation/realism_beforeafter/realism_report_zh_assets/` |
| Metrics | `reports/augmentation/final_metrics/realism_metrics.json` |

## Reference inpaint (earlier baseline)

Given a **normal** image, **reference defect**, and **target mask**, `FLUX.1-Kontext-dev` edits the masked region so morphology follows the reference while unmasked coating stays stable.

Historical smoke runs (not shipped in this repo):

- `flux_kontext_reference_inpaint_seed5252_n6` — baseline Kontext prompt, 6 samples
- `flux_kontext_strong_edit_seed5252_s2_s4` — strong-edit ablation

## Environment

Use the project-local venv only:

```bash
cd /mnt/data/ningde/battery-defect-constrained-generation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev,generation]'
python -m pytest -q
```

Generation uses the shared infer venv at `/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer` with `PYTHONPATH=src` and `HF_TOKEN` from `data/secrets/hf_token`.

## Data Prep

```bash
python scripts/download_coatingvision.py --output data/raw/coatingvision
python scripts/prepare_coatingvision.py \
  --source data/raw/coatingvision \
  --output data/processed/coatingvision_mvtec
```

## Generate

```bash
env PYTHONPATH=src HF_TOKEN=... \
  /mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer/bin/python \
  scripts/run_flux_kontext_reference_inpaint.py \
  --output-root data/generated/flux_kontext_reference_inpaint_seed5252_n6 \
  --limit 6 --seed 5252
```

Strong-edit replay for selected manifest indices:

```bash
... scripts/run_flux_kontext_reference_inpaint.py \
  --replay-manifest data/generated/flux_kontext_reference_inpaint_seed5252_n6/manifest.json \
  --sample-indices 2,4 \
  --prompt-profile strong_edit \
  --output-root data/generated/flux_kontext_strong_edit_seed5252_s2_s4
```

## Evaluate And Report

```bash
python scripts/evaluate_inpaint_generation.py \
  --manifest data/generated/flux_kontext_reference_inpaint_seed5252_n6/manifest.json \
  --output-dir reports/flux_kontext_reference_inpaint/eval_seed5252_n6

python scripts/build_flux_kontext_gallery_pdf.py
```

# Approach A — Production Augmentation Run

**Run ID:** `flux_kontext_augmented_n36x5_realism`

## Summary

| Item | Value |
|------|-------|
| Model | `black-forest-labs/FLUX.1-Kontext-dev` (12B) |
| Clean images | 36 |
| Variants per image | 5 |
| **Total variants** | **180** |
| Mean accepted IoU | 0.468 |
| LPIPS mean / median | 0.113 / 0.070 |
| FID / KID | 179.3 / 0.056 |

**Approach A** = defect placement augmentation + Prompt Agent closed loop + LPIPS selection/gate. No realism prompt clause, no seam-blend (see Approach B `realismB` for ablation).

## Dataset layout (MVTec-compatible)

```
data/generated/flux_kontext_augmented_n36x5_realism/
  manifest.json          # full provenance + agent trajectory + metrics
  summary.json
  p{0,1,2}/
    inference_config.json
    images/*_aug{k}.png
    ground_truth/*_aug{k}_mask.png
    labels/*_aug{k}.txt   # YOLO bbox
```

## Key visual assets

| Asset | Path |
|-------|------|
| Slides (PDF) | `reports/augmentation/full_agent_slides_zh.pdf` |
| Slides bundle | `reports/augmentation/full_agent_slides_zh_bundle/` |
| Placement sweeps (PPT) | `reports/augmentation/realism_beforeafter/realism_report_zh_assets/ppt_*_placement_grid.png` |
| Hero gallery | `reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_*.png` |
| Metrics JSON | `reports/augmentation/final_metrics/realism_metrics.json` |

## Reproduce

See root `README.md`. Generation uses the infer venv at `/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer` with `PYTHONPATH=src` and `HF_TOKEN`.

# LPIPS-driven realism selection, gate, and before/after report

Date: 2026-06-09
Status: Approved (user: "做，执行到底，彻底完成为止")

## Problem

The defect-placement augmentation agent turns clean coating images into labeled
defective variants by relocating real defect templates and repainting them through the
ceiling-calibrated three-ruler closed loop (diff-IoU vs ceiling, `inside_mae`,
`outside_ssim`). Selection among attempts is **IoU-dominant** (`composite_score`), and the
`RealismGate` only checks *detectability* (anomaly contrast/peak) and *seam* continuity.

Nothing in the pipeline measures whether the repainted defect **looks real**. The
escalation ladder maximizes contrast/visibility (good for IoU + detectability) but maximal
contrast is exactly what makes a defect look painted/fake. We want to raise the
**perceptual realism** of produced variants and measure it quantitatively.

## Goal (this round)

Full pipeline, but selection-only (Approach A — no generation changes):

1. **Measure** realism with a perceptual metric.
2. **Select** the most realistic attempt that still passes the existing rulers.
3. **Gate** out fake-looking variants.
4. **Report** before/after on the existing 36-image / 180-variant dataset.

Explicitly out of scope this round: changing prompts/params/blending (Approach B).

## Metric definition

- **Per-variant (pairwise, aligned):** `LPIPS(crop(generated, bbox), crop(placed_reference, bbox))`.
  `placed_reference` is the clean image with the *real* defect crop hard-pasted at the
  *same* bbox the agent targeted, so the pair is pixel-aligned. Low LPIPS = the repaint
  matches the real defect texture at that location. This is the **gate + selection** signal.
  Crops are taken with `pad_frac=0.25` padding (clamped to image bounds) and resized to the
  LPIPS net input.
- **Set-level (report only):** FID + KID between the pool of generated defect crops and the
  pool of real defect crops. KID leads (more reliable at small n); FID reported with a
  small-sample caveat. Not used for per-variant decisions.

## Components

### New: `src/battery_defect_lab/augmentation/perceptual.py`
- `crop_defect_region(image_rgb, bbox_xywh, pad_frac=0.25) -> np.ndarray` — padded, clamped bbox crop.
- `PerceptualScorer` (Protocol): `distance(gen_crop, ref_crop) -> float`. Keeps
  `agent_runner` torch-free; tests inject a deterministic stub.
- `LpipsScorer` (concrete): lazy-loads `lpips.LPIPS(net="alex")` on CUDA if available,
  resizes both crops to a fixed size, normalizes to [-1, 1], returns the scalar distance.
  Torch/lpips imported inside the class so module import stays light.

### `src/battery_defect_lab/prompt_agent.py` (minimal, backward-compatible)
- `AttemptResult` gains `realism: float | None = None`.
- `run_job(..., realism_fn: Callable[[np.ndarray], float] | None = None, realism_explore: int = 0)`.
  - **`realism_fn is None` → byte-identical to today** (early-stop at first "ok", select by
    `composite_score`). The 81 existing tests must still pass unchanged.
  - When provided: record the realism of each attempt; on an "ok" attempt do **not** break
    immediately — reseed (`seed_offset += 1`, **same strength_level**, no extra escalation)
    and continue for up to `realism_explore` additional attempts (bounded by `max_attempts`)
    to gather more "ok" candidates; then set `accepted_index` to the **min-LPIPS "ok"**
    candidate. If no attempt is "ok", fall back to the current `composite_score` argmax.
  - The IoU ceiling + three rulers remain the feasibility filter; realism is only the
    objective used to choose among feasible attempts.

### `src/battery_defect_lab/augmentation/realism_gate.py` (additive)
- Add `max_lpips: float | None = None` to `RealismGate`.
- `evaluate(..., lpips: float | None = None)` appends reason `"low_perceptual_realism"`
  when `lpips is not None and lpips > max_lpips`. `RealismResult` gains an `lpips` field.
  Detectability + seam logic unchanged; `None` lpips → check skipped (backward compatible).

### `src/battery_defect_lab/augmentation/agent_runner.py` (still torch-free)
- `process_clean_image` / `run_augmentation` accept an injected `scorer: PerceptualScorer | None`.
- Build a per-slot `realism_fn` closure capturing `placed.placed_reference` + `placed.bbox`
  + `scorer`; pass it (and `config.realism_explore`) into `agent.run_job`.
- Pass the accepted attempt's LPIPS into `gate.evaluate(lpips=...)`.
- `AugmentationConfig` gains `realism_explore: int = 0`, `max_lpips: float | None = None`,
  `lpips_pad_frac: float = 0.25`. When `scorer is None`, behavior is unchanged.

### `src/battery_defect_lab/augmentation/dataset_writer.py`
- Record per-variant `lpips` (in the `realism` dict) and per-attempt LPIPS inside the
  `agent.trajectory` entries, so the report reads them directly.

### Scripts
- `scripts/run_augmentation_agent.py` / `run_augmentation_parallel.py`: instantiate
  `LpipsScorer`, inject it, add CLI flags `--max-lpips`, `--realism-explore`,
  `--lpips-pad-frac`, `--lpips-net`. Parallel orchestrator forwards them to workers.
- **New `scripts/eval_realism_report.py`:** for one or more dataset roots, read the manifest,
  **reconstruct `placed_reference`** per variant deterministically (load
  `source_template_defect` + `source_template_mask`, resize to clean size, tight-crop, apply
  recorded `transform`, paste at recorded `placement.bbox_xywh` onto the clean image),
  compute per-variant LPIPS, plus set-level FID/KID between generated defect crops and the
  real-defect-crop pool. Emit `realism_metrics.json`, a before/after comparison plot, and a
  side-by-side montage. Includes a real-vs-real LPIPS baseline (pairs of real defect crops)
  for context.

## Data flow

```
clean image ──▶ TemplateLibrary.sample ──▶ MaskPlacementSampler.sample
   └─ placed_mask, placed_reference (real defect pasted at new bbox), bbox
        │
        ▼
PromptOptimizationAgent.run_job(..., realism_fn, realism_explore)
   rulers (IoU ceiling / inside_mae / outside_ssim) = feasibility filter
   realism_fn = LPIPS(gen[bbox], placed_reference[bbox]) per attempt
   accepted = min-LPIPS among "ok" attempts (fallback: composite_score)
        │
        ▼
RealismGate.evaluate(..., lpips)  → reject if detectability/seam/lpips fail
        │
        ▼
AugmentationWriter.write_variant  → image + tight mask + YOLO + manifest(lpips, trajectory)
```

## Threshold calibration (3-phase execution)

1. **Measure:** run `eval_realism_report.py` on existing `flux_kontext_augmented_n36x5` →
   current accepted-LPIPS distribution + real-vs-real LPIPS baseline.
2. **Set & regenerate:** set `--max-lpips` ≈ 90th percentile of the current accepted-LPIPS
   distribution; run the new pipeline on the same 36 clean images with `--realism-explore 3`
   (3 workers, background, GPU ≥100 GB monitored, auto parallel fallback per standing rules).
3. **Report:** before/after LPIPS (mean/median/percentiles), FID/KID, accept/reject counts,
   and a side-by-side montage.

## Error handling

- LPIPS scorer load failure → script aborts with a clear message (scorer is required for the
  new run; the agent loop without a scorer is the old behavior and stays valid).
- Empty/degenerate crop (tiny bbox) → expand to a minimum size before LPIPS; if still empty,
  treat realism as `+inf` (worst) so it is never selected and the gate rejects it.
- FID with too-few samples → emit KID + warning instead of a misleading FID.

## Testing

- `perceptual.py`: crop math (padding, clamping, min-size); `LpipsScorer` test skipped if
  torch/lpips unavailable.
- `prompt_agent`: (a) `realism_fn=None` produces identical selection to before; (b) stub
  scorer makes the loop pick the lower-LPIPS "ok" candidate.
- `realism_gate`: `max_lpips` reject path + backward-compatible `None`.
- `eval_realism_report`: `reconstruct_placed_reference` reproduces the sampler's paste;
  FID/KID numeric sanity (zero distance for identical pools).
- Full suite stays green.

## Non-goals

- No prompt/param/blending changes (Approach B).
- No increase in variants-per-image (user explicitly wants quality, not quantity).

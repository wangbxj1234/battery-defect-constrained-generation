# Defect-Placement Data-Augmentation Agent — Design Spec

Date: 2026-06-09
Status: Approved (design) — pending implementation plan
Project: `battery-defect-constrained-generation`

## 1. Motivation

The existing **prompt-optimization agent** (`src/battery_defect_lab/prompt_agent.py`)
reproduces a *real* defect back onto a normal coating image **at that defect's own
ground-truth mask location**, tuned to match a real reference. It proves the
generator *can* render convincing defects (the closed loop lifts mask-IoU from
~0.24 baseline to ~0.59), but it does **not** grow the dataset: every output is a
synthetic copy of a defect that already exists, at the place it already exists.

For real **data augmentation** we need to turn each clean (good) image into
multiple labeled *defective* variants by placing defects at **new, controllable
locations and shapes**, with labels suitable for any downstream task. This spec
designs an agent that does exactly that while reusing the proven generate → grade
→ diagnose → correct → best-of-N machinery unchanged.

## 2. Locked requirements (from brainstorming)

| Decision | Value |
| --- | --- |
| Purpose | General-purpose: emit labeled images + per-pixel masks + bboxes + type labels; downstream task decided later |
| Generation strategy | **Mask-first** (control position via a synthesized target mask) |
| Augmentation axes | **Position** and **shape** only (not size/type/count/severity as primary axes) |
| Placement region | **Anywhere**, uniform random, mask must fit fully in bounds |
| Multiplier | **~5x** accepted defective variants per clean source image |
| Quality gate | Reuse existing gate (three rulers + closed-loop correction + best-of-N) **plus** a realism/detectability check |
| Defects per variant | **Single** defect per variant (count not varied) |
| Shape variety | Rotation/flip of real mask templates enabled |

## 3. Chosen approach: "Relocate a real template" (Approach A)

At a new location there is no real defect to anchor on. Approach A solves this by
**moving a real template**: a real `(defect_crop, local_mask, type)` triple is
translated (and optionally rotated/flipped) to the new position, and the real
defect crop is composited into the clean image to act as **both** the IP-adapter /
contrastive reference **and** the ceiling source. This keeps the existing agent's
calibration valid end-to-end:

- `ceiling` = score of (real crop composited into `placed_mask`) — still meaningful.
- `target_iou = 0.7 × ceiling` — still per-job adaptive.
- Three rulers (diff-IoU position, `inside_mae` visibility, `outside_ssim` structure) — unchanged.
- Contrastive CFG (`CLEAN_NEGATIVE_PROMPT` + `TRUE_CFG_LADDER`) and escalation — unchanged.

The generator then re-paints the region so it blends natively into the clean image
rather than looking pasted; the real crop only seeds texture and calibration.

Rejected alternatives:
- **B (prompt-only placement):** loses the ceiling calibration (the mechanism that
  fixed the "painter barely drew" failure), making unattended QC fragile.
- **C (hybrid reference, absolute target):** gives up the per-job adaptive target
  that keeps acceptance robust across very different mask sizes.

## 4. Components

All new code lives in a new subpackage `src/battery_defect_lab/augmentation/`
plus one orchestrator script. The existing `PromptOptimizationAgent`,
`AdaptivePromptPolicy`, `evaluate_attempt`, `classify_failure`, and the Kontext
inpaint helpers are **reused without modification**.

### 4.1 `augmentation/template_library.py`
- Indexes real `(defect_image, GT_mask)` pairs from
  `data/processed/coatingvision_mvtec/{test/coating_defect, ground_truth/coating_defect}`.
- Filters by mask area fraction (reuse the existing `_filtered_masks` logic;
  defaults `min=0.002`, `max=0.08`).
- Resolves the defect **type** per template via the CoatingVision classification
  lookup already in `kontext_prompts.py` (`Surface_Crack` / `Delamination` /
  `Pinhole` / `unclassified`).
- Produces a `Template` object: tightly-cropped defect patch, local binary mask,
  type label, source ids.
- Exposes deterministic sampling given an RNG/seed.

### 4.2 `augmentation/placement.py` — `MaskPlacementSampler`
- Input: target clean-image size, a `Template`, RNG.
- Optionally rotates/flips the template mask (shape variety), then picks a new
  **uniform** top-left position such that the transformed mask is fully in bounds.
- Outputs:
  - `placed_mask`: full-size binary mask (label seed).
  - `placed_reference`: the clean image with the real defect crop composited at the
    new location (Poisson/alpha blend at the seam) — used as ceiling source and
    IP-adapter image.
  - `transform`: record of rotation/flip/translation for provenance.
- **Diversity helper:** given already-accepted placements for the same clean image,
  reject candidates whose center distance is below a threshold or whose mask-IoU
  with an existing placement is above a threshold.

### 4.3 Augmentation `generate()` callback
- Thin wrapper over `build_kontext_inpaint_kwargs` + `run_kontext_inpaint`:
  `image=clean`, `mask_image=placed_mask`, `image_reference`/`ip_adapter_image=placed_reference`,
  prompt/params supplied by `AdaptivePromptPolicy`.
- Runs in the inference venv (`/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer`)
  with `PYTHONPATH=<project>/src` and HF token, mirroring `run_agent_parallel`.

### 4.4 Reuse of `PromptOptimizationAgent.run_job`
Called per variant slot with `normal_gray=clean`, `reference_gray=placed_reference`,
`base_mask=placed_mask`, `defect_types=[template.type]`, the augmentation
`generate` callback, plus `max_attempts` / `ceiling_ratio`. No changes to the agent.

### 4.5 `augmentation/realism_gate.py`
Runs **after** the agent accepts on the three rulers:
- **Detectability:** `LightweightPatchDetector` (fit on `train/good`) must flag the
  inside-mask region above a margin (the defect is actually anomalous to a detector).
- **Seam check:** boundary discontinuity of the placed region must be below a
  threshold (no obvious paste edge); `outside_ssim` already guards global structure.
- Fail → signal the slot loop to bump seed / retry within budget, else drop the slot.

### 4.6 `augmentation/dataset_writer.py`
- Final label mask = pseudo-mask from `|generated − clean|` at the configured
  quantile, **intersected with** the (dilated) `placed_mask` → tight, clean edges.
- Derive bbox from the final mask. Type label from the template.
- Writes an **MVTec-compatible** layout (drop-in for existing eval / anomalib):
  ```
  data/generated/augmented/<run>/
    images/<clean_stem>_aug{k}.png
    ground_truth/<clean_stem>_aug{k}_mask.png
    labels/<clean_stem>_aug{k}.txt        # YOLO: class cx cy w h (normalized)
    manifest.json                          # provenance + metrics
  ```
- `manifest.json` per accepted variant records: source clean path, template id,
  position/transform, full agent `trajectory[]`, final metrics, realism-gate
  scores, and accept flags.

### 4.7 `scripts/run_augmentation_agent.py` (orchestrator)
- Iterates clean images × 5 accepted slots; per slot loop: sample template →
  sample placement → run agent → realism gate → diversity check → write or retry
  (capped total tries per slot).
- Reuses the `run_agent_parallel.py` sharding pattern (one FLUX pipeline per
  worker) and `run_with_gpu_guard.py` (enforce ≥100 GB VRAM; if below, increase
  parallel workers / fall back), per the project's standing GPU rules.
- Default run is background + continuous monitoring (process alive, log growth,
  error keywords, completion marker, GPU mem/util).

## 5. Per-variant data flow

```
clean image
  └─ for k in 1..5 (retry until accepted or slot cap):
       template = library.sample()
       placed_mask, placed_reference, transform = placement.sample(clean.size, template)
       result = agent.run_job(normal=clean, reference=placed_reference,
                              base_mask=placed_mask, defect_types=[template.type],
                              generate=aug_generate, max_attempts, ceiling_ratio)
       if not result.accepted: continue            # resample template/position
       if not realism_gate.passes(...): continue    # bump seed / retry
       if not diversity_ok(placed_mask, accepted):  continue
       writer.write(clean, generated, final_mask, bbox, type, provenance)
```

## 6. Error handling

| Condition | Action |
| --- | --- |
| Transformed mask cannot fit in bounds | Resample position/transform |
| Agent exhausts `max_attempts` without acceptance | Drop slot, resample template/position (capped total tries per slot) |
| Blank/degenerate output | Existing `_assert_nonblank_image` guard rejects; counts as failed attempt |
| Realism gate fails | Bump seed and retry within budget, else drop |
| All 5 slots cannot be filled for an image | Record partial count in manifest, continue to next image |
| GPU OOM / low VRAM | `run_with_gpu_guard` fallback; increase parallel workers |

## 7. Testing

Unit tests (project `.venv`, no GPU):
- `placement`: transformed mask fully in bounds; transform round-trips; diversity
  threshold rejects near-duplicates.
- `template_library`: area-fraction filtering; correct type lookup.
- `dataset_writer`: final mask is tight (within dilated placed mask); bbox matches
  mask extents; MVTec paths and YOLO label format correct.
- `realism_gate`: passes on a strong synthetic defect, fails on a no-op copy.
- End-to-end smoke: 1 clean × 1 variant with a **stubbed `generate()`** (returns a
  pre-baked composited image) running the full slot loop without a GPU.

## 8. Success criteria

1. Given the clean set, the agent emits ~5 accepted labeled variants per image in
   the MVTec-compatible layout with valid masks, bboxes, and type labels.
2. Each accepted variant passes the three rulers (ceiling-relative IoU target,
   `inside_mae` visibility, `outside_ssim` structure) **and** the realism gate.
3. The 5 variants per clean image are spatially diverse (above the placement
   distance/IoU thresholds).
4. `manifest.json` provides full provenance for every variant.
5. No orphan training/monitoring processes; GPU usage consistent with the
   ≥100 GB rule (or documented parallel fallback).

## 9. Non-goals (YAGNI)

- Varying defect type / size / count / severity as primary axes (position + shape only).
- Coating-region or learned spatial-prior placement (uniform anywhere chosen).
- Modifying the existing `PromptOptimizationAgent` internals.
- New detection-model training in this spec (output is general-purpose labels).

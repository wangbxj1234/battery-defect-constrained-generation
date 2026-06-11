"""Defect-placement data-augmentation agent.

Turns each clean (good) coating image into multiple labeled *defective* variants by
relocating real defect templates (a real ``(defect, GT-mask)`` pair) to new, randomly
sampled positions/shapes on the clean image, then driving the proven
:class:`~battery_defect_lab.prompt_agent.PromptOptimizationAgent` closed loop to
repaint the defect so it blends natively.

Modules
-------
- :mod:`~battery_defect_lab.augmentation.template_library` -- index + sample real
  defect templates and extract a tight crop + local mask.
- :mod:`~battery_defect_lab.augmentation.placement` -- ``MaskPlacementSampler``:
  relocate (translate + optional flip/rot90) a template to a new in-bounds position,
  build the placed mask and a "real-pasted" placed reference, plus diversity control.
- :mod:`~battery_defect_lab.augmentation.realism_gate` -- detectability + seam check
  applied after the agent's three rulers accept an attempt.
- :mod:`~battery_defect_lab.augmentation.dataset_writer` -- tight label mask, bbox,
  type, and an MVTec-compatible dataset layout with a provenance manifest.
"""

from battery_defect_lab.augmentation.placement import (
    MaskPlacementSampler,
    PlacedDefect,
    PlacementError,
    placement_diversity_ok,
)
from battery_defect_lab.augmentation.realism_gate import RealismGate, RealismResult
from battery_defect_lab.augmentation.template_library import (
    Template,
    TemplateAssets,
    TemplateLibrary,
    load_template_assets,
)

__all__ = [
    "MaskPlacementSampler",
    "PlacedDefect",
    "PlacementError",
    "placement_diversity_ok",
    "RealismGate",
    "RealismResult",
    "Template",
    "TemplateAssets",
    "TemplateLibrary",
    "load_template_assets",
]

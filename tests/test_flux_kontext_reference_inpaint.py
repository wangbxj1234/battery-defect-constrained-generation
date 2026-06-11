from PIL import Image

from scripts import run_flux_kontext_reference_inpaint as kontext_run


def test_build_kontext_kwargs_uses_true_reference_condition_inputs() -> None:
    normal = Image.new("RGB", (64, 48), (120, 120, 120))
    reference = Image.new("RGB", (64, 48), (80, 80, 80))
    mask = Image.new("L", (64, 48), 255)

    kwargs = kontext_run.build_kontext_inpaint_kwargs(
        normal=normal,
        reference=reference,
        mask=mask,
        prompt="copy the reference defect",
        seed=123,
        num_inference_steps=12,
        guidance_scale=3.5,
        true_cfg_scale=1.0,
    )

    assert kwargs["image"] is normal
    assert kwargs["image_reference"] is reference
    assert kwargs["ip_adapter_image"] is reference
    assert kwargs["mask_image"] is mask
    assert kwargs["height"] == 48
    assert kwargs["width"] == 64
    assert kwargs["num_inference_steps"] == 12
    assert kwargs["guidance_scale"] == 3.5
    assert kwargs["true_cfg_scale"] == 1.0


def test_reference_prompt_is_not_side_by_side_composite_language() -> None:
    lowered = kontext_run.REFERENCE_KONTEXT_PROMPT.lower()

    assert "two panels" not in lowered
    assert "left panel" not in lowered
    assert "right panel" not in lowered
    assert "reference defect" in lowered


def test_strong_edit_prompt_deemphasizes_preservation_language() -> None:
    lowered = kontext_run.STRONG_EDIT_KONTEXT_PROMPT.lower()

    assert "preserve all unmasked" not in lowered
    assert "clearly visible" in lowered
    assert "crack lines" in lowered


def test_resolve_prompt_prefers_explicit_override() -> None:
    assert kontext_run.resolve_prompt("default", "custom prompt") == "custom prompt"
    assert kontext_run.resolve_prompt("strong_edit", None) == kontext_run.STRONG_EDIT_KONTEXT_PROMPT


def test_reference_calibrated_profile_builds_loaded_sample_prompt() -> None:
    assert "reference_calibrated" in kontext_run.PROMPT_PROFILES

    normal = Image.new("L", (10, 10), 120)
    reference = Image.new("L", (10, 10), 90)
    mask = Image.new("L", (10, 10), 0)
    mask.putpixel((0, 0), 255)

    prompt, types, features = kontext_run.resolve_prompt_for_loaded_sample(
        prompt_profile="reference_calibrated",
        prompt_override=None,
        reference_defect_path=None,
        labels_csv=None,
        normal=normal.convert("RGB"),
        reference_defect=reference.convert("RGB"),
        target_mask=mask,
    )

    assert types == ["unclassified"]
    assert features is not None
    assert "Clearly visible inside mask" in prompt
    assert features["polarity"] == "dark"
    assert len(prompt.split()) <= 45


def test_normalize_generated_size_restores_target_resolution() -> None:
    generated = Image.new("RGB", (1184, 880), (120, 120, 120))

    normalized = kontext_run.normalize_generated_size(generated, target_size=(640, 480))

    assert normalized.size == (640, 480)

from pathlib import Path

from battery_defect_lab import kontext_prompts


def test_image_stem_from_reference_mask_path() -> None:
    assert kontext_prompts.image_stem_from_reference_path("image_1514_mask.png") == "image_1514"


def test_lookup_reference_defect_types_for_known_crack_sample() -> None:
    labels_csv = Path("data/raw/coatingvision/extracted/classification/labels.csv")
    types = kontext_prompts.lookup_reference_defect_types("image_1437.jpg", labels_csv=labels_csv)

    assert types == ["Surface_Crack"]


def test_lookup_reference_defect_types_for_mixed_sample() -> None:
    labels_csv = Path("data/raw/coatingvision/extracted/classification/labels.csv")
    types = kontext_prompts.lookup_reference_defect_types(
        "data/processed/coatingvision_mvtec/ground_truth/coating_defect/image_1514_mask.png",
        labels_csv=labels_csv,
    )

    assert types == ["Surface_Crack", "Pinhole"]


def test_build_typed_prompt_mentions_defect_type_and_morphology() -> None:
    prompt = kontext_prompts.build_typed_kontext_prompt(["Surface_Crack", "Pinhole"])

    assert "Surface_Crack" in prompt
    assert "Pinhole" in prompt
    assert "crack lines" in prompt
    assert "pinholes" in prompt.lower()
    assert len(prompt.split()) < 45


def test_reference_calibrated_prompt_limits_large_mask_fill() -> None:
    prompt = kontext_prompts.build_reference_calibrated_kontext_prompt(
        defect_types=["Surface_Crack", "Pinhole"],
        mask_fraction=0.14,
        reference_inside_mae=9.2,
        reference_coverage_fraction=0.18,
        polarity="dark",
        structure="sparse thin lines with small pits",
    )

    assert "Surface_Crack+Pinhole" in prompt
    assert "reference defect image as visual guidance" in prompt
    assert "Preserve unmasked" in prompt
    assert "clearly visible" not in prompt
    assert len(prompt.split()) <= 45


def test_reference_calibrated_prompt_boosts_small_high_contrast_mask() -> None:
    prompt = kontext_prompts.build_reference_calibrated_kontext_prompt(
        defect_types=["Surface_Crack", "Pinhole"],
        mask_fraction=0.018,
        reference_inside_mae=17.1,
        reference_coverage_fraction=0.62,
        polarity="dark",
        structure="dense lines and pits",
    )

    assert prompt.startswith(
        "Copy Surface_Crack+Pinhole defect from reference into masked region on normal battery coating."
    )
    assert "Clearly visible inside mask" in prompt
    assert "pinholes" in prompt.lower()
    assert "Match reference contrast and width" in prompt
    assert len(prompt.split()) <= 45

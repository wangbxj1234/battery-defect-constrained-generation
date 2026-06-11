#!/usr/bin/env python
"""Build combined PDF for hero-group fixed-seed placement sweeps."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from battery_defect_lab.runtime import PROJECT_ROOT

SUMMARY_PATH = PROJECT_ROOT / "data/generated/fixed_seed_placement_sweeps/all_hero_groups_summary.json"
OUTPUT_DIR = PROJECT_ROOT / "reports/augmentation/realism_beforeafter"
ASSETS_REL = "realism_report_zh_assets"

DISPLAY = {
    "Surface_Crack": "Surface Crack",
    "Pinhole": "Pinhole",
    "unclassified": "Unclassified",
}


def _tex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def _table_rows(placements: list[dict]) -> str:
    lines = []
    for item in placements:
        label = _tex_escape(item["label"])
        lpips = item["lpips"]
        flag = "好" if lpips <= 0.1 else ("差" if lpips > 0.2 else "中")
        lines.append(f"{label} & {lpips:.4f} & {flag} \\\\")
    return "\n".join(lines)


def _good_ratio(placements: list[dict], threshold: float = 0.1) -> str:
    good = sum(1 for item in placements if item["lpips"] <= threshold)
    return f"{good}/{len(placements)}"


def main() -> None:
    if not SUMMARY_PATH.is_file():
        raise SystemExit(f"Missing {SUMMARY_PATH}; run placement sweeps first.")

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    sections: list[str] = []

    for idx, group in enumerate(data["groups"], start=1):
        class_name = group.get("class_name", "")
        display = DISPLAY.get(class_name, class_name)
        template = group["template_name"]
        clean = group["clean_name"]
        seed = group["fixed_seed"]
        source = group["source_record_name"]
        source_lpips = group["source_lpips"]
        montage = f"{ASSETS_REL}/replay_{Path(template).stem}_{Path(clean).stem}_fixed_seed_placements.png"
        prompt = _tex_escape(group["accepted_prompt"])

        sections.append(
            f"""
\\section*{{{idx}. {display} (模板 {template})}}
\\textbf{{最佳变体：}}\\texttt{{{_tex_escape(source)}}}（catalog LPIPS {source_lpips:.4f}）\\\\
\\textbf{{固定：}}背景 \\texttt{{{_tex_escape(clean)}}}，seed {seed}，prompt 不变；\\textbf{{变量：}}mask 位置/旋转。

\\small\\texttt{{{prompt}}}

\\vspace{{4pt}}
\\begin{{center}}
\\includegraphics[width=\\textwidth]{{{montage}}}
\\end{{center}}

\\textbf{{LPIPS $\\leq 0.1$：}} {_good_ratio(group["placements"], 0.1)} \\quad
\\textbf{{LPIPS $\\leq 0.2$：}} {_good_ratio(group["placements"], 0.2)}

\\begin{{tabular}}{{lcc}}
\\toprule
Placement & LPIPS & 判定 \\\\
\\midrule
{_table_rows(group["placements"])}
\\bottomrule
\\end{{tabular}}
"""
        )

    tex = f"""\\documentclass[11pt,a4paper]{{ctexart}}
\\usepackage{{geometry}}
\\geometry{{margin=1.2cm}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\setlength{{\\parindent}}{{0pt}}
\\title{{\\textbf{{Hero 三组 · 固定 Prompt+Seed · 仅变 Mask 位置/旋转}}}}
\\date{{\\today}}
\\begin{{document}}
\\maketitle

\\textbf{{实验设定：}}对 hero 选用的三个模板组（Surface Crack / Pinhole / Unclassified），
各取 catalog 中 LPIPS 最低的变体，锁定其 prompt 与采纳 seed，在同一干净背景上仅改变缺陷 mask 的位置与 rot90/flip（8 个新 placement + 原始位置对照）。

{"".join(sections)}

\\section*{{总括}}
\\begin{{itemize}}
  \\item Surface Crack（579）：9 个 placement 中 4 个 LPIPS $\\leq 0.1$；宽模板横向平移时部分位置仍稳定。
  \\item Pinhole（1465）：5/9 $\\leq 0.2$，4/9 $\\leq 0.1$；小孔洞对局部纹理更敏感。
  \\item Unclassified（2168）：仅 2/9 $\\leq 0.2$；该组 seed 5454 对位置变化最不稳定，需更谨慎选位或换 seed。
  \\item 与 image\\_2085 对比：2085 在 seed 8071 下 8/9 $\\leq 0.1$；三组 hero 模板的位置鲁棒性差异明显。
\\end{{itemize}}

\\end{{document}}
"""

    tex_path = OUTPUT_DIR / "hero_placement_sweeps_zh.tex"
    tex_path.write_text(tex, encoding="utf-8")

    log_path = OUTPUT_DIR / "hero_placement_sweeps_zh.log"
    result = subprocess.run(
        ["xelatex", "-interaction=nonstopmode", "-output-directory", str(OUTPUT_DIR), tex_path.name],
        cwd=OUTPUT_DIR,
        capture_output=True,
        text=True,
    )
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    pdf_path = OUTPUT_DIR / "hero_placement_sweeps_zh.pdf"
    if result.returncode != 0 and not pdf_path.is_file():
        raise SystemExit(f"xelatex failed; see {log_path}")
    print(pdf_path)


if __name__ == "__main__":
    main()

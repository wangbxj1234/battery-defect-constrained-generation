#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

FIGSHARE_ARTICLE_ID = "29260121"
FIGSHARE_API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CoatingVision files from Figshare.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/coatingvision"))
    parser.add_argument("--metadata-only", action="store_true", help="Only write Figshare metadata and links.")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = _fetch_json(FIGSHARE_API_URL)
    (args.output / "figshare_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    files = metadata.get("files", [])
    link_lines = [f"# CoatingVision Figshare files\n\nArticle: https://figshare.com/articles/dataset/{FIGSHARE_ARTICLE_ID}\n"]
    for file_info in files:
        name = file_info["name"]
        download_url = file_info["download_url"]
        link_lines.append(f"- [{name}]({download_url})")
        if not args.metadata_only:
            destination = args.output / name
            if destination.exists():
                continue
            urllib.request.urlretrieve(download_url, destination)

    (args.output / "DOWNLOADS.md").write_text("\n".join(link_lines) + "\n", encoding="utf-8")
    print(f"Wrote CoatingVision metadata to {args.output}")


def _fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))


if __name__ == "__main__":
    main()

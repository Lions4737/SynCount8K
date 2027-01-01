#!/usr/bin/env python3
"""Validate a SynCount8K imagefolder without importing training dependencies."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath

COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
               7: "seven", 8: "eight", 9: "nine"}
CATEGORIES = (
    "airplanes", "apples", "backpacks", "baseball gloves", "bears", "birds",
    "bowls", "cars", "cats", "cell phones", "clocks", "cows", "cups", "dogs",
    "donuts", "elephants", "horses", "sheep", "sports balls", "ties",
)


def validate_dataset(data_dir: Path, *, strict: bool = False,
                     verify_images: bool = False) -> dict:
    root = data_dir.resolve(strict=True)
    metadata = root / "metadata.jsonl"
    errors = []
    seen = set()
    cells = Counter()
    counts = Counter()
    rows = 0
    image_module = None
    if verify_images:
        from PIL import Image
        image_module = Image
    with metadata.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                name = row.get("file_name")
                if not isinstance(name, str) or not name.strip() or "\\" in name:
                    raise ValueError("file_name must be a nonempty POSIX relative path")
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts or ":" in relative.parts[0]:
                    raise ValueError("file_name must stay inside the dataset directory")
                image_path = root.joinpath(*relative.parts).resolve()
                if root not in image_path.parents:
                    raise ValueError("image path or symlink escapes the dataset directory")
                if image_path in seen:
                    raise ValueError("duplicate image path")
                seen.add(image_path)
                if not image_path.is_file():
                    raise ValueError(f"missing image: {name}")
                if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    raise ValueError(f"unsupported image extension: {name}")
                if not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError("text must be a nonempty caption")
                count = row.get("count")
                if type(count) is not int or count not in COUNT_WORDS:
                    raise ValueError("count must be an integer from 2 to 9")
                word = COUNT_WORDS[count]
                prefix = word + "_"
                category = row.get("category")
                if category is None:
                    folder = relative.parent.name
                    if not folder.startswith(prefix):
                        raise ValueError("provide category or use <count_word>_<category> folders")
                    category = folder[len(prefix):]
                if not isinstance(category, str) or not category.strip():
                    raise ValueError("category must be a nonempty string")
                if strict:
                    if category not in CATEGORIES:
                        raise ValueError(f"unexpected category: {category}")
                    caption = row["text"].lower().strip()
                    expected_prefix = f"a photo of {word} {category}"
                    if caption != expected_prefix and not caption.startswith(expected_prefix + " "):
                        raise ValueError("caption does not start with the expected count and category")
                if image_module:
                    with image_module.open(image_path) as image:
                        image.verify()
                cells[(category, count)] += 1
                counts[count] += 1
            except (ValueError, OSError, IndexError) as error:
                errors.append(f"line {line_number}: {error}")
    if not rows:
        errors.append("metadata contains no records")
    if strict:
        if rows != 8000:
            errors.append(f"expected 8000 records, found {rows}")
        for category in CATEGORIES:
            for count in COUNT_WORDS:
                number = cells[(category, count)]
                if number != 50:
                    errors.append(f"expected 50 images for {category}/{count}, found {number}")
    return {
        "valid": not errors,
        "records": rows,
        "categories": sorted({category for category, _ in cells}),
        "count_histogram": dict(sorted(counts.items())),
        "category_count_cells": len(cells),
        "images_verified": verify_images,
        "strict": strict,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--strict", action="store_true", help="require the full balanced 8,000-image release")
    parser.add_argument("--verify-images", action="store_true", help="decode image headers with Pillow")
    parser.add_argument("--report", type=Path, help="also save the JSON report")
    args = parser.parse_args()
    try:
        report = validate_dataset(args.data_dir, strict=args.strict, verify_images=args.verify_images)
    except (OSError, ImportError) as error:
        parser.exit(1, f"Dataset validation failed: {error}\n")
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(output, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

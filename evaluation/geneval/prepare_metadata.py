import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split Geneval metadata into counting and non-counting subsets."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "prompts" / "evaluation_metadata.jsonl",
        help="Path to Geneval evaluation_metadata.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/geneval/splits"),
        help="Directory to write split metadata files",
    )
    return parser.parse_args()


def load_metadata(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_no}: expected JSON object")
            if "prompt" not in record or "tag" not in record:
                raise ValueError(f"Line {line_no}: missing prompt or tag")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    args = parse_args()
    records = load_metadata(args.input)

    counting = [record for record in records if record.get("tag") == "counting"]
    non_counting = [record for record in records if record.get("tag") != "counting"]
    tags = Counter(record.get("tag", "unknown") for record in records)

    output_dir = args.output_dir
    write_jsonl(output_dir / "geneval_all.jsonl", records)
    write_jsonl(output_dir / "geneval_counting.jsonl", counting)
    write_jsonl(output_dir / "geneval_non_counting.jsonl", non_counting)

    summary = {
        "input": str(args.input),
        "total": len(records),
        "counting": len(counting),
        "non_counting": len(non_counting),
        "tags": dict(sorted(tags.items())),
        "outputs": {
            "all": str(output_dir / "geneval_all.jsonl"),
            "counting": str(output_dir / "geneval_counting.jsonl"),
            "non_counting": str(output_dir / "geneval_non_counting.jsonl"),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

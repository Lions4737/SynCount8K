#!/usr/bin/env python3
"""Run the research T2I-CompBench numeracy shim against an installed checkout.

The scorer remains the checkout's original UniDet_eval/numeracy_eval.py.
--dry-run validates its location without loading any detector or image model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outpath", required=True)
    parser.add_argument("--compbench-root", type=Path, default=os.environ.get("COMPBENCH_ROOT"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scorer", type=Path, help="Override the bundled original numeracy_eval.py")
    args = parser.parse_args()

    if args.compbench_root is None:
        parser.error("Set COMPBENCH_ROOT or pass --compbench-root to the original checkout")
    root = args.compbench_root.resolve()
    working_dir = root / "UniDet_eval"
    bundled = Path(__file__).resolve().parent / "upstream" / "UniDet_eval"
    scorer = args.scorer.resolve() if args.scorer else bundled / "numeracy_eval.py"
    if not scorer.is_file():
        parser.error(f"Missing original scorer: {scorer}")
    # Resolve before changing directory: the research scorer reads relative
    # resources from UniDet_eval, but outpath is chosen by the caller.
    outpath = Path(args.outpath).resolve()
    if args.dry_run:
        print(json.dumps({"scorer": str(scorer), "scorer_sha256": hashlib.sha256(scorer.read_bytes()).hexdigest(),
                          "working_directory": str(working_dir), "outpath": str(outpath)}, indent=2))
        return

    from PIL import Image

    if not hasattr(Image, "LINEAR"):
        Image.LINEAR = Image.BILINEAR

    os.chdir(working_dir)
    sys.path.insert(0, str(working_dir))
    sys.path.insert(0, str(bundled))
    sys.argv = ["numeracy_eval.py", "--outpath", str(outpath)]
    runpy.run_path(str(scorer), run_name="__main__")


if __name__ == "__main__":
    main()

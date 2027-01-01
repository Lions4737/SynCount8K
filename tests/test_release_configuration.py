"""CPU checks for the author-selected release settings; no ML imports or launches."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class EvaluationSheetTests(unittest.TestCase):
    def test_selected_splits_preserve_16000_original_image_jobs(self):
        index = json.loads((ROOT / "evaluation/prompts/index_16k.json").read_text())
        self.assertEqual({row["split"] for row in index["manifests"]}, {"seen", "zero_shot"})
        for entry in index["manifests"]:
            with self.subTest(split=entry["split"]):
                source = ROOT / entry["source_json"]
                sheet = ROOT / entry["csv"]
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), entry["source_sha256"])
                self.assertEqual(hashlib.sha256(sheet.read_bytes()).hexdigest(), entry["csv_sha256"])
                originals = json.loads(source.read_text())
                with sheet.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(originals), 16000)
                self.assertEqual(len(rows), 16000)
                self.assertEqual(len({row["image_relpath"] for row in rows}), 16000)
                counts = collections.Counter((row["object"], row["int_number"]) for row in originals)
                self.assertEqual(len(counts), 160)
                self.assertEqual(set(counts.values()), {100})
                for number, (row, original) in enumerate(zip(rows, originals)):
                    self.assertEqual(int(row["record_index"]), number)
                    for key in entry["preserved_fields"]:
                        self.assertEqual(row[key], str(original[key]))


class TrainingLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="syncount-release-settings-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.data = self.path / "data"
        self.data.mkdir()
        (self.data / "metadata.jsonl").write_text("")
        self.output = self.path / "output"
        self.output.mkdir()
        for name in ("prompt_cache_meta.json", "prompt_embeds.npy", "prompt_embeds_mask.npy"):
            (self.output / name).write_bytes(b"")
        self.capture = self.path / "capture-python"
        self.capture.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
        self.capture.chmod(0o755)

    def launch(self, model, **settings):
        env = dict(os.environ)
        for name in ("NUM_MACHINES", "MACHINE_RANK", "MAIN_PROCESS_IP", "MAIN_PROCESS_PORT", "NUM_PROCESSES"):
            env.pop(name, None)
        env.update(DATA_DIR=str(self.data), OUTPUT_DIR=str(self.output),
                   TRAIN_PYTHON=str(self.capture), PRECOMPUTE_PROMPTS="0")
        env.update(settings)
        result = subprocess.run(["bash", str(ROOT / "scripts" / ("train_" + model + ".sh"))],
                                cwd=self.path, env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    @staticmethod
    def flag(argv, name):
        return argv[argv.index(name) + 1]

    def test_main_rates_are_corrected_and_original_batches_retained(self):
        for model, expected in (("sdxl", 32), ("flux2_klein", 4), ("qwen_image", 8)):
            with self.subTest(model=model):
                argv = self.launch(model)
                self.assertEqual(float(self.flag(argv, "--learning_rate")), 1e-4)
                batch = int(self.flag(argv, "--train_batch_size"))
                accumulation = int(self.flag(argv, "--gradient_accumulation_steps"))
                processes = int(self.flag(argv, "--num_processes"))
                self.assertEqual(batch * accumulation * processes, expected)

    def test_qwen_supports_two_nodes_with_one_process_per_node(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                argv = self.launch("qwen_image", NUM_MACHINES="2", MACHINE_RANK=str(rank),
                                   MAIN_PROCESS_IP="127.0.0.1", NUM_PROCESSES="2")
                self.assertEqual(self.flag(argv, "--num_machines"), "2")
                self.assertEqual(self.flag(argv, "--machine_rank"), str(rank))
                self.assertEqual(self.flag(argv, "--num_processes"), "2")
                self.assertEqual(float(self.flag(argv, "--learning_rate")), 1e-4)


if __name__ == "__main__":
    unittest.main()

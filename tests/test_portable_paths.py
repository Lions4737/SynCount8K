"""CPU checks for model-source resolution and explicit benchmark inputs."""
import contextlib
import csv
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SDXL_CACHE = ".cache/hf/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ModelSourceTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module("portable_research_paths", ROOT / "generation/_research_paths.py")
        self.temp = tempfile.TemporaryDirectory(prefix="syncount-model-paths-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_fresh_cache_uses_hub_id_without_loading_packages_or_changing_environment(self):
        for offline in ("0", "1"):
            with self.subTest(offline=offline), mock.patch.dict(os.environ, {"HF_HOME": str(self.directory), "SYNCOUNT8K_OFFLINE": offline}, clear=True):
                before = dict(os.environ)
                self.assertEqual(self.module.research_path(SDXL_CACHE), "stabilityai/stable-diffusion-xl-base-1.0")
                self.assertEqual(dict(os.environ), before)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_existing_pinned_snapshot_and_hub_cache_override_take_precedence(self):
        selected_cache = self.directory / "hub-override"
        snapshot = selected_cache / SDXL_CACHE.removeprefix(".cache/hf/hub/")
        snapshot.mkdir(parents=True)
        with mock.patch.dict(os.environ, {"HF_HOME": str(self.directory / "other-home"), "HF_HUB_CACHE": str(selected_cache)}, clear=True):
            self.assertEqual(self.module.research_path(SDXL_CACHE), str(snapshot))

    def test_explicit_model_source_is_preserved(self):
        with mock.patch.dict(os.environ, {"SYNCOUNT8K_MODEL_SOURCE": "checkpoints/custom-model"}, clear=True):
            self.assertEqual(self.module.research_path(SDXL_CACHE), "checkpoints/custom-model")


class CountGenInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="syncount-compbench-inputs-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.checkout = self.directory / "checkout"
        prompts = self.checkout / "examples/dataset/numeracy_val.txt"
        prompts.parent.mkdir(parents=True)
        prompts.write_text("\n".join(f"prompt {number}" for number in range(300)) + "\n")
        self.output = self.directory / "evaluation"
        self.environment = mock.patch.dict(os.environ, {"COMPBENCH_ROOT": str(self.checkout), "COMPBENCH_EVAL_ROOT": str(self.output)}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.module = load_module("portable_compbench_inputs", ROOT / "evaluation/compbench/prepare_and_summarize_numeracy_300.py")

    def test_explicit_split_root_preserves_all_original_seed_and_prompt_indices(self):
        source = self.directory / "countgen"
        expected = {}
        for part in range(1, 11):
            folder = source / f"part{part:02d}"
            folder.mkdir(parents=True)
            for index in range(30):
                qid = (part - 1) * 30 + index
                image = folder / f"image_seed_{42 + qid:06d}.png"
                image.write_bytes(b"fixture")
                expected[qid] = image
        os.environ["COMPBENCH_COUNTGEN_OUTPUT_ROOT"] = str(source)
        result = self.module.link_countgen()
        self.assertEqual(result["images_linked"], 300)
        samples = Path(result["samples_dir"])
        self.assertEqual(len(list(samples.glob("*.png"))), 300)
        for qid, source_image in expected.items():
            self.assertEqual((samples / f"prompt {qid}_{qid:06d}.png").resolve(), source_image)

    def test_unconfigured_countgen_does_not_reuse_old_countgen_scores(self):
        old_score = self.output / "countgen_300/annotation_num/score.txt"
        old_score.parent.mkdir(parents=True)
        old_score.write_text("avg:1.0 num:300")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.module.main()
        with (self.output / "numeracy_300_comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({row["model"] for row in rows}, {"sdxl_300", "lora_300"})
        self.assertIn("Skipping CountGen", log.getvalue())
        self.assertTrue(old_score.exists())

    def test_configured_missing_split_layout_is_rejected(self):
        source = self.directory / "wrong-layout"
        source.mkdir()
        os.environ["COMPBENCH_COUNTGEN_OUTPUT_ROOT"] = str(source)
        with self.assertRaisesRegex(FileNotFoundError, "part01"):
            self.module.link_countgen()


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("validate_dataset", Path(__file__).resolve().parents[1] / "scripts" / "validate_dataset.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        image = self.root / "two" / "two_apples" / "000.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"header checks are optional")
        self.row = {"file_name": "two/two_apples/000.png", "text": "a photo of two apples", "count": 2}

    def validate(self, rows, **kwargs):
        (self.root / "metadata.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return MODULE.validate_dataset(self.root, **kwargs)

    def test_original_layout(self):
        result = self.validate([self.row])
        self.assertTrue(result["valid"])
        self.assertEqual(result["count_histogram"], {2: 1})

    def test_rejects_duplicate_and_traversal(self):
        self.assertFalse(self.validate([self.row, self.row])["valid"])
        self.row["file_name"] = "../outside.png"
        self.assertIn("inside", self.validate([self.row])["errors"][0])

    def test_rejects_symlink_escape(self):
        outside = self.root.parent / (self.root.name + "-outside.png")
        outside.write_bytes(b"outside")
        self.addCleanup(outside.unlink)
        (self.root / "escape.png").symlink_to(outside)
        self.row["file_name"] = "escape.png"
        self.assertIn("escapes", self.validate([self.row])["errors"][0])

    def test_rejects_missing_invalid_count_and_empty(self):
        self.assertFalse(self.validate([])["valid"])
        self.row["count"] = True
        self.assertFalse(self.validate([self.row])["valid"])
        self.row["count"] = 2
        self.row["file_name"] = "missing.png"
        self.assertFalse(self.validate([self.row])["valid"])

    def test_strict_requires_full_balance_and_matching_caption(self):
        self.assertFalse(self.validate([self.row], strict=True)["valid"])
        self.row["text"] = "a photo of three apples"
        self.assertIn("caption", self.validate([self.row], strict=True)["errors"][0])


if __name__ == "__main__":
    unittest.main()

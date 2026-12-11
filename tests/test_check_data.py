from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

CLI = Path(__file__).resolve().parents[1] / "train.py"


class InputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("cats", "dogs"):
            folder = self.root / name
            folder.mkdir()
            Image.new("RGB", (224, 224), (120, 20, 30)).save(folder / "0.PNG")

    def check(self):
        return subprocess.run([sys.executable, "-B", str(CLI), "--data-dir", str(self.root), "--check-data"],
                              cwd=self.root, capture_output=True, text=True)

    def test_valid(self):
        (self.root / "cats" / "note.txt").write_text("fixture")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("1 readable, 0 invalid"), 2)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_empty_and_missing(self):
        (self.root / "cats" / "0.PNG").unlink()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("cats: 0 readable", result.stdout)
        (self.root / "cats").rmdir()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("cats:", result.stderr)

    def test_corrupt(self):
        (self.root / "dogs" / "broken.jpg").write_bytes(b"not an image")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("dogs: 1 readable, 1 invalid", result.stdout)
        self.assertIn("broken.jpg", result.stderr)

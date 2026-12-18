"""Consistency of the release supplement with the frozen prompt selection."""
import csv
import hashlib
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPEAT = ROOT / "results/repeat"


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class RepeatTests(unittest.TestCase):
    def test_identical_selection(self):
        cases = [hashlib.sha256(row["id"].encode()).hexdigest()[:24]
                 for row in read(ROOT / "evaluation/selection.csv")]
        rows = read(REPEAT / "requests.csv")
        self.assertEqual([r["case_hash"] for r in rows], cases * 36)
        order = ("1D 1B 1A 2A 2B 2D "
                 "3P 3B 3D 3V 3X 3A 4A 4X 4V 4D 4B 4P "
                 "5P 5B 5D 5V 5X 5A 6A 6X 6V 6D 6B 6P "
                 "7P 7B 7A 8A 8B 8P").split()
        self.assertEqual([r["visit"] for r in rows], [v for v in order for _ in cases])

    def test_kernel_table(self):
        rows = read(REPEAT / "kernel.csv")
        self.assertEqual(len(rows), 6)
        for r in rows:
            self.assertEqual((r["baseline_variant"], r["candidate"]), ("609", "1909"))
            diff = float(r["candidate_tps"]) - float(r["baseline"])
            self.assertAlmostEqual(diff, float(r["delta"]), delta=0.00011)
            self.assertLess(float(r["lo"]), diff)
            self.assertLess(diff, float(r["hi"]))
            if r["matching_only"] == "1":
                self.assertEqual(r["tokens0"], r["tokens1"])

    def test_supplement_links(self):
        for uri in re.findall(r'\]\(([^)]+)\)', (REPEAT / "README.md").read_text()):
            if not uri.startswith("https://"):
                self.assertTrue((REPEAT / uri.split("#")[0]).exists(), uri)


if __name__ == "__main__":
    unittest.main()

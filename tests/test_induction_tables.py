import json
import tempfile
import unittest
from pathlib import Path

from rank1 import induction_tables as ind
from rank1 import tables


class InductionResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = json.loads((ind.REFERENCE / "decisions.json").read_text())
        cls.result = ind.build(cls.runs)

    def test_archived_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, rows in self.result.items():
                path = Path(tmp) / (name + ".csv")
                tables.write(path, rows)
                self.assertEqual(path.read_text(), (ind.REFERENCE / path.name).read_text(), name)

    def test_counts_and_thresholds(self):
        self.assertEqual(len(self.result["top1"]), 48)
        self.assertEqual(len(self.result["top_indices"]), 12 * 496)
        self.assertEqual(len(self.result["cases_28"]), 3 * 28)
        self.assertTrue(ind.ranking(150, 120, 29)["both"])
        self.assertFalse(ind.ranking(150, 120, 30)["necessary"])
        for name, expected in [
            ("totals_28", [(9, 23, 7), (21, 25, 18), (22, 25, 20)]),
            ("by_method", [(6, 11, 6), (7, 12, 7), (8, 12, 8), (0, 0, 0)]),
        ]:
            self.assertEqual(
                [(r["sufficient"], r["necessary"], r["both"]) for r in self.result[name]], expected
            )
        delta = [x for x in self.result["by_rank"] if x["method"] == "DeltaMask"]
        self.assertEqual(
            [(x["full"], x["keep"], x["remove"]) for x in delta],
            [(450, 448, 0), (450, 421, 0), (448, 385, 0), (450, 272, 7)],
        )
        for x in self.result["top1"]:
            if x["rank"] == 64 and x["method"] in ["DeltaMask", "Contrastive IG"]:
                self.assertEqual(x["rank64_first_passing_k"], 2)

    def test_protocols_stay_separate(self):
        directions = self.result["activation_removal"]
        for rank, protocol, full, own in [
            (1, "original_192", 446, 4),
            (1, "padded_288", 448, 5),
            (1, "real_tokens_288", 448, 3),
            (64, "original_192", 450, 0),
        ]:
            rows = [r for r in directions if r["rank"] == rank and r["protocol"] == protocol]
            self.assertEqual([r["seed"] for r in rows], [0, 1, 2])
            self.assertEqual(sum(r["full_hits"] for r in rows), full)
            self.assertEqual(sum(r["own_hits"] for r in rows), own)
        self.assertEqual(sum(x["read_hits"] for x in self.result["alignment"] if x["rank"] == 1), 58)
        with self.assertRaises(ValueError):
            ind.count("0" * 329)
        with self.assertRaises(ValueError):
            ind.count("1" * 329 + "x")

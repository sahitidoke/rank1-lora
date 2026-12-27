import unittest

from rank1 import tables
from rank1.models import ORG6, registry
from rank1.prompts import load_set


class Tables(unittest.TestCase):
    def test_published_counts(self):
        data = list(tables.rows())
        expected = {
            ("svd", "original"): (7, 19, 5, [2, 16, 4, 2, 32, 2]),
            ("ig", "original"): (18, 21, 15, [1, 8, 2, 1, 8, 1]),
            ("deltamask", "disjoint"): (19, 21, 17, [1, 8, 2, 1, 4, 4]),
        }
        bykey = {(s["method"], s["protocol"]): s for s in tables.aggregate(data)}
        for key, (keep, remove, both, budgets) in expected.items():
            s = bykey[key]
            self.assertEqual((s["n"], s["sufficient"], s["necessary"], s["both"]), (24, keep, remove, both))
            self.assertEqual([s[o] for o in ORG6], budgets)
        self.assertEqual(bykey["ig", "disjoint"]["both"], 15)

    def test_eligible_ids(self):
        self.assertEqual(len(registry()), 30)
        for task in ORG6:
            data = load_set(task, metadata=True)
            self.assertEqual(len(data["ig"]), 48)
            items = data["items"]
            self.assertEqual(len({i["id"] for i in items}), len(items))
            diff = sum(i.get("abl", False) and not i["heldout"] for i in items)
            self.assertEqual(diff, {"math": 28, "dish": 7}.get(task, 0))

    def test_thresholds_and_missing_arm(self):
        out = tables.classify(1.0, 0.0, 0.8, 0.2, 0.0, 0.0)
        self.assertTrue(out["sufficient"])
        self.assertFalse(out["necessary"])
        self.assertTrue(out["code_necessary"])
        self.assertIsNone(tables.classify(1.0, 0.0, 0.9, None, 0.0, 0.0)["both"])

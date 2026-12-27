import unittest, tempfile
from pathlib import Path
from benchmark import compare

toy = Path(__file__).with_name("toy.csv")


class TestBenchmark(unittest.TestCase):
    def run_case(self, p=toy, mods=("candidate",), ref="damped", threshold=2):
        return compare(p, list(mods), "persistence", ref, threshold)

    def test_components(self):
        r = self.run_case()
        a, b = r["stations"]
        self.assertEqual(a["site_id"], "001")
        self.assertEqual(a["increment"], 0.25)
        self.assertAlmostEqual(a["share"], 2 / 3)
        self.assertIsNone(b["share"])
        self.assertEqual(r["summary"][0]["positive"], 1)
        self.assertAlmostEqual(r["summary"][0]["ratio"], 2.8)

    def test_coverage(self):
        r = self.run_case(mods=["candidate", "alternative"])
        self.assertEqual(r["summary"][0]["stations"], 1)
        self.assertEqual(sum(v["missing"] for v in r["coverage"]), 1)
        self.assertEqual(self.run_case(ref="new_reference")["stations"][0]["increment"], -0.25)
        self.assertFalse(self.run_case(threshold=100)["summary"])

    def test_invalid_roles_and_blanks(self):
        for name in ["site_id", "y_true", "persistence", "unknown"]:
            with self.assertRaises(ValueError):
                self.run_case(mods=[name])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "toy.csv"
            f.write_text(toy.read_text().replace("11.25,10.5,11", "11.25,10.5"))
            with self.assertRaises(ValueError):
                self.run_case(f)

    def test_registry(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "toy.csv"
            s = toy.read_text()
            for v in (
                s + s.splitlines(True)[1],
                s.replace("01-08", "01-09"),
                s.replace("11.25", "inf"),
                s.replace("001,", " ,"),
            ):
                f.write_text(v)
                with self.assertRaises(ValueError):
                    self.run_case(f)
            f.write_text(
                s.replace("10,12,11.5,11.25", "10,10,10,10").replace(
                    "12,10,10.5,10.75", "12,12,12,12"
                )
            )
            row = self.run_case(f)["stations"][0]
            for k in ("share", "skill_first", "skill_second"):
                self.assertIsNone(row[k])


if __name__ == "__main__":
    unittest.main()

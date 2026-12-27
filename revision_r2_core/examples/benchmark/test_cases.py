import csv
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import cases

START = date(2015, 1, 1)


def series(n=1461, missing=()):
    return {
        START + timedelta(i): None if i in missing else 12 + 9 * math.sin(i / 58) + math.sin(i / 3)
        for i in range(n)
    }


class TestCases(unittest.TestCase):
    train, evaluate = (START, date(2016, 12, 31)), (date(2018, 1, 1), date(2018, 12, 31))

    def test_registry(self):
        gap = (date(2018, 3, 1) - START).days
        got, _ = cases.build({"001": series(missing=(gap,))}, self.train, self.evaluate, (1, 7), 32)
        for h in (1, 7):
            issues = {k[2] for k in got if k[1] == h}
            days = [self.evaluate[0] + timedelta(i) for i in range(365 - h)]
            self.assertEqual(issues, {d for d in days if gap not in ((d - START).days, (d - START).days + h)})

    def test_history(self):
        short = {d: y for d, y in series().items() if d >= date(2018, 1, 1)}
        got, unfitted = cases.build({"001": short}, self.train, self.evaluate, (1,), 32)
        self.assertEqual(min(k[2] for k in got), date(2018, 2, 1))
        self.assertEqual(unfitted, ["001"])
        self.assertNotIn("damped", next(iter(got.values())))

    def test_linear_reference(self):
        """A target that depends linearly on the predictors is recovered, and only the named future is used."""
        days = [START + timedelta(i) for i in range(1461)]
        air = {d: 8 + 10 * math.sin(i / 58) + 3 * math.sin(i * i / 7) for i, d in enumerate(days)}
        y = {days[0]: 9.0, days[1]: 9.5}
        for a, b, c in zip(days, days[1:], days[2:]):
            y[c] = 0.7 * y[b] + 0.1 * y[a] + 0.15 * air[c] + 0.03 * air[b]
        extra = {d: [v] for d, v in air.items()}
        got = {}
        for name, future in (("issue", []), ("future", [0])):
            cases_, unfitted = cases.build({"001": y}, self.train, self.evaluate, (1,), 32, {"001": extra}, [0], future)
            self.assertEqual(unfitted, [])
            got[name] = math.sqrt(sum((v["linear"] - v["y_true"]) ** 2 for v in cases_.values()) / len(cases_))
            damped = math.sqrt(sum((v["damped"] - v["y_true"]) ** 2 for v in cases_.values()) / len(cases_))
        self.assertLess(got["issue"], damped)
        self.assertLess(got["future"], 0.05 * got["issue"])
        # Weather after the issue day must not reach a forecast that does not declare it.
        changed = {d: [v + 100 * (d > date(2018, 6, 30))] for d, v in air.items()}
        a, b = (cases.build({"001": y}, self.train, self.evaluate, (1,), 32, {"001": e}, [0], [])[0] for e in (extra, changed))
        key = ("001", 1, date(2018, 6, 30), date(2018, 7, 1))
        self.assertEqual(a[key]["linear"], b[key]["linear"])

    def test_end_to_end(self):
        here = Path(__file__).parent
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with (d / "obs.csv").open("w") as f:
                f.write("site_id,date,temperature,region\n")
                for s in ("001", "002"):
                    for day, y in series().items():
                        f.write(f"{s},{day},{y:.3f},{s[-1]}\n")
            head = "site_id,horizon,issue_date,target_date,prediction\n"
            rows = [
                f"001,1,{date(2018, 1, 1) + timedelta(i)},{date(2018, 1, 2) + timedelta(i)},10\n"
                for i in range(150)
            ]
            (d / "m.csv").write_text(head + "".join(rows))
            cmd = [sys.executable, here / "cases.py", d / "obs.csv", "--train", "2015-01-01", "2016-12-31"]
            cmd += ["--evaluate", "2018-01-01", "2018-12-31", "--leads", "1", "--out", d / "c.csv"]
            r = subprocess.run([*cmd, "--forecast", f"m={d / 'm.csv'}"], capture_output=True, text=True)
            self.assertIn("m: 578 of 728 cases have no forecast", r.stdout)
            r = subprocess.run(
                [sys.executable, here / "benchmark.py", d / "c.csv", "--models", "m", "--out", d / "o"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("Warning: 002, lead 1 excluded: 0 of 364 cases shared", r.stderr)
            with (d / "o" / "summary.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["cases"], "150")
            (d / "m.csv").write_text(head + rows[0] + rows[0])
            r = subprocess.run([*cmd, "--forecast", f"m={d / 'm.csv'}"], capture_output=True, text=True)
            self.assertIn("duplicate case 001, lead 1, issue 2018-01-01", r.stderr)


if __name__ == "__main__":
    unittest.main()

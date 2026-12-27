#!/usr/bin/env python3
"""Compare forecast columns against two references. Python 3.11, no downloads."""

import argparse
import csv
import gzip
from collections import defaultdict, Counter
from datetime import date
import math
from pathlib import Path
import random
import sys
from statistics import median, fmean

KEY = ("site_id", "horizon", "issue_date", "target_date")


def number(text, column, line):
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"Row {line}: {column} is not a number: {text!r}") from None


def bounds(values):
    v = sorted(values)
    pos = [(len(v) - 1) * q for q in (0.025, 0.975)]
    return [v[int(i)] + (i - int(i)) * (v[min(int(i) + 1, len(v) - 1)] - v[int(i)]) for i in pos]


def resample(rows, draws, seed):
    """95% limits for the median increment and median share from whole-region resampling."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["region"]].append(r)
    names = sorted(groups)
    if len(names) < 2:
        return [None, None], [None, None]
    rng = random.Random(seed)
    increments, shares = [], []
    for _ in range(draws):
        sample = [r for g in rng.choices(names, k=len(names)) for r in groups[g]]
        increments.append(median(r["increment"] for r in sample))
        pos = [r["share"] for r in sample if r["share"] is not None]
        if pos:
            shares.append(median(pos))
    return bounds(increments), bounds(shares) if shares else [None, None]


def compare(path, models, first, second, minimum, regions=None, draws=2000, seed=1):
    names = [first, second, *models]
    if set(names).intersection({*KEY, "y_true"}):
        raise ValueError("Observation and registry fields cannot serve as forecasts")
    if minimum < 1 or len(set(names)) != len(names) or not models:
        raise ValueError(
            "Specify separate, unique references and candidates and a positive minimum"
        )
    cases = defaultdict(list)
    totals = Counter()
    available = Counter()
    seen = set()
    observed = {}
    region = {}
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        required = {*KEY, "y_true", *names} | ({regions} if regions else set())
        headers = rows.fieldnames or []
        if not required.issubset(headers) or len(headers) != len(set(headers)):
            raise ValueError("Check column names. Required fields: " + str(sorted(required)))
        for row in rows:
            if None in row or None in row.values():
                raise ValueError("Uneven column count at row " + str(rows.line_num))
            site = row["site_id"].strip()
            line = rows.line_num
            try:
                h = int(row["horizon"])
                t, u = (date.fromisoformat(row[c]) for c in KEY[-2:])
            except ValueError as e:
                raise ValueError(f"Row {line}: use a whole-day lead and ISO dates ({e})") from None
            key = (site, h, t, u)
            if not site:
                raise ValueError(f"Row {line}: site_id is blank")
            if h <= 0 or (u - t).days != h:
                raise ValueError(f"Row {line}: target_date minus issue_date must equal the lead {h}")
            if key in seen:
                raise ValueError(f"Row {line}: duplicate case for {site}, lead {h}, issue {t}")
            seen.add(key)
            y = number(row["y_true"], "y_true", line)
            if not math.isfinite(y):
                raise ValueError(f"Row {line}: y_true has no valid observation")
            if observed.setdefault((site, u), y) != y:
                raise ValueError(f"Row {line}: y_true differs from an earlier row for {site}, {u}")
            if regions and region.setdefault(site, row[regions].strip()) != row[regions].strip():
                raise ValueError(f"Row {line}: more than one {regions} for {site}")
            totals[site, h] += 1
            r = {}
            for name in names:
                if not row[name].strip():
                    continue
                pred = number(row[name], name, line)
                if not math.isfinite(pred):
                    raise ValueError(f"Row {line}: leave {name} blank if the forecast is missing")
                available[site, h, name] += 1
                r[name] = (pred - y) ** 2
            if len(r) == len(names):
                cases[site, h].append(r)
    if not seen:
        raise ValueError("Empty case registry")
    coverage = []
    stations = []
    summary = []
    for (site, h), n in sorted(totals.items()):
        group = cases[site, h]
        for name in names:
            count = available[site, h, name]
            coverage.append(
                dict(
                    site_id=site,
                    horizon=h,
                    model=name,
                    registry=n,
                    available=count,
                    missing=n - count,
                    intersection=len(group),
                    reported=int(len(group) >= minimum),
                )
            )
        if len(group) < minimum:
            continue

        def error(name):
            return math.sqrt(fmean(v[name] for v in group))

        p, d = error(first), error(second)
        for name in models:
            x = error(name)
            stations.append(
                dict(
                    site_id=site,
                    region=region.get(site),
                    horizon=h,
                    model=name,
                    n=len(group),
                    rmse=x,
                    first_rmse=p,
                    second_rmse=d,
                    skill_first=1 - x / p if p else None,
                    skill_second=1 - x / d if d else None,
                    total=p - x,
                    baseline=p - d,
                    increment=d - x,
                    share=(p - d) / (p - x) if p > x else None,
                )
            )
    for h, name in sorted({(x["horizon"], x["model"]) for x in stations}):
        rows = [x for x in stations if x["horizon"] == h and x["model"] == name]
        pos = [r["share"] for r in rows if r["share"] is not None]
        total = fmean(r["total"] for r in rows)
        cells = [k for k in totals if k[1] == h]
        skill = {k: [r[k] for r in rows if r[k] is not None] for k in ("skill_first", "skill_second")}
        limits = resample(rows, draws, seed) if regions else ([None, None], [None, None])
        summary.append(
            dict(
                horizon=h,
                model=name,
                registry_stations=len(cells),
                registry_cases=sum(totals[k] for k in cells),
                cases=sum(r["n"] for r in rows),
                stations=len(rows),
                positive=len(pos),
                median_rmse=median(r["rmse"] for r in rows),
                median_skill_first=median(skill["skill_first"]) if skill["skill_first"] else None,
                median_skill_second=median(skill["skill_second"]) if skill["skill_second"] else None,
                median_total=median(r["total"] for r in rows),
                median_increment=median(r["increment"] for r in rows),
                mean_increment=fmean(r["increment"] for r in rows),
                median_share=median(pos) if pos else None,
                ratio=fmean(r["baseline"] for r in rows) / total if total > 0 else None,
                increment_low=limits[0][0],
                increment_high=limits[0][1],
                share_low=limits[1][0],
                share_high=limits[1][1],
            )
        )
    return {"coverage": coverage, "stations": stations, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("toy.csv"))
    parser.add_argument("--models", nargs="+", default=["candidate"])
    parser.add_argument("--first", default="persistence")
    parser.add_argument("--second", default="damped")
    parser.add_argument("--minimum", type=int)
    parser.add_argument("--regions", help="column with the region of each station")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("comparison"))
    args = parser.parse_args()
    minimum = (
        args.minimum
        if args.minimum is not None
        else (2 if args.csv.resolve() == Path(__file__).with_name("toy.csv").resolve() else 100)
    )
    try:
        results = compare(
            args.csv,
            args.models,
            args.first,
            args.second,
            minimum,
            args.regions,
            args.draws,
            args.seed,
        )
    except ValueError as e:
        raise SystemExit(f"{args.csv}: {e}")
    cells = {}
    for r in results["coverage"]:
        cells.setdefault((r["site_id"], r["horizon"]), []).append(r)
    for (site, h), rows in cells.items():
        r = rows[0]
        if r["reported"]:
            continue
        gaps = ", ".join(f"{x['model']} {x['missing']}" for x in rows if x["missing"])
        print(
            f"Warning: {site}, lead {h} excluded: {r['intersection']} of {r['registry']} cases "
            f"shared, {minimum} needed" + (f" (missing forecasts: {gaps})" if gaps else ""),
            file=sys.stderr,
        )
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        dest = args.out / (name + ".csv")
        with dest.open("w", encoding="utf8", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        print(dest, len(rows), "rows")
    if not results["summary"]:
        raise SystemExit("No cell meets the coverage requirement. See coverage.csv")


if __name__ == "__main__":
    main()

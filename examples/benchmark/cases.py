#!/usr/bin/env python3
"""Build the case table for benchmark.py. Python 3.11, no downloads.

Observations: site_id,date,temperature, optionally region and other daily columns. A blank is a missing value.
Forecasts:    site_id,horizon,issue_date,target_date,prediction, one file per model.
A case is eligible if temperature was observed on the issue and target dates and the
record started at least --history days before. A missing forecast stays as a blank.

--inputs names daily columns known at issue. They add a linear reference (column "linear"), one
least-squares regression per station and lead on the training years. --future names the columns
that are also known up to the target date. Give a model and its reference the same types of input.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from operator import mul
from pathlib import Path

DAY = timedelta(days=1)


def table(path, required, parse):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        absent = [c for c in required if c not in (rows.fieldnames or [])]
        if absent:
            raise ValueError(f"{path}: missing column {', '.join(absent)}")
        for row in rows:
            try:
                yield parse(row)
            except (AttributeError, ValueError) as e:
                raise ValueError(f"{path}, row {rows.line_num}: {e}") from None


def number(text):
    text = text.strip()
    if not text:
        return None
    if not math.isfinite(x := float(text)):
        raise ValueError("leave a missing value blank")
    return x


def forecast(r):
    t, u, h = date.fromisoformat(r["issue_date"]), date.fromisoformat(r["target_date"]), int(r["horizon"])
    if h < 1 or (u - t).days != h:
        raise ValueError(f"target_date minus issue_date must equal the lead {h}")
    return (r["site_id"].strip(), h, t, u), r["prediction"].strip()


def observations(path, columns=()):
    """Water temperature, region and the extra daily columns, by station."""

    def parse(r):
        values = [number(r[c]) for c in ("temperature", *columns)]
        return r["site_id"].strip(), date.fromisoformat(r["date"]), values, (r.get("region") or "").strip()

    series, extra, region = defaultdict(dict), defaultdict(dict), {}
    for site, day, (y, *rest), area in table(path, ("site_id", "date", "temperature", *columns), parse):
        if day in series[site]:
            raise ValueError(f"{path}: two rows for {site} on {day}")
        series[site][day], extra[site][day] = y, rest
        if region.setdefault(site, area) != area:
            raise ValueError(f"{path}: more than one region for {site}")
    return series, region, extra


def basis(day):
    x = 2 * math.pi * day.timetuple().tm_yday / 365.2425
    return [1.0] + [f(k * x) for k in (1, 2, 3) for f in (math.sin, math.cos)]


def dot(a, b):
    return sum(map(mul, a, b))


def solve(a, b):
    n = len(b)
    m = [row[:] + [v] for row, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda j: abs(m[j][i]))
        m[i], m[p] = m[p], m[i]
        if abs(m[i][i]) < 1e-12:
            raise ValueError("the predictors are not independent")
        for j in range(i + 1, n):
            q = m[j][i] / m[i][i]
            m[j] = [u - q * v for u, v in zip(m[j], m[i])]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - dot(m[i][:n], x)) / m[i][i]
    return x


def least_squares(rows, y):
    """Normal equations with every column scaled to unit mean square."""
    columns = list(zip(*rows))
    scale = [math.sqrt(dot(c, c) / len(c)) or 1.0 for c in columns]
    columns = [[v / s for v in c] for c, s in zip(columns, scale)]
    n, k = len(y), len(columns)
    a = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            a[i][j] = a[j][i] = dot(columns[i], columns[j]) / n
    return [b / s for b, s in zip(solve(a, [dot(c, y) / n for c in columns]), scale)]


def damping(values, start, end, terms):
    """Harmonic climatology and lag-one anomaly coefficient from the training years."""
    train = {d: y for d, y in values.items() if start <= d <= end and y is not None}
    if len(train) < 365:
        return None
    beta = least_squares([terms[d] for d in train], list(train.values()))
    anomaly = {d: y - dot(beta, terms[d]) for d, y in train.items()}
    pairs = [(anomaly[d], anomaly[d + DAY]) for d in anomaly if d + DAY in anomaly]
    if len(pairs) < 30:
        return None
    phi = sum(u * v for u, v in pairs) / sum(u * u for u, _ in pairs)
    return beta, min(max(phi, 0.0), 0.999)


def predictors(t, h, anomaly, extra, inputs, future):
    """Intercept, annual cycle, recent anomalies and, for each input, the issue-day value and two means."""
    q = 2 * math.pi * ((t + h * DAY).timetuple().tm_yday - 1) / 365.2425
    last = {n: [v for i in range(n) if (v := anomaly.get(t - i * DAY)) is not None] for n in (3, 7)}
    before = anomaly.get(t - DAY)
    x = [1.0, math.sin(q), math.cos(q), anomaly[t], anomaly[t] if before is None else before]
    x += [sum(last[n]) / len(last[n]) for n in (3, 7)]
    windows = [([t - i * DAY for i in range(n)], inputs) for n in (1, 3, 7)]
    windows += [([t + h * DAY], future)] + ([([t + i * DAY for i in range(1, h + 1)], future)] if h > 1 else [])
    for days, columns in windows:
        rows = [extra.get(d) for d in days]
        if None in rows:
            return None
        for j in columns:
            v = [r[j] for r in rows]
            if None in v:
                return None
            x.append(sum(v) / len(v))
    return x


def add_linear(cases, values, fit, terms, extra, train, inputs, future, h, site):
    """Regress the error of damped persistence on the training years and correct the evaluated cases."""
    beta, phi = fit
    normal = {d: dot(beta, terms[d]) for d in values}
    anomaly = {d: None if y is None else y - normal[d] for d, y in values.items()}
    damped = lambda t: normal[t + h * DAY] + phi**h * anomaly[t]  # noqa: E731
    rows, error = [], []
    for t in values:
        u = t + h * DAY
        if t < train[0] or u > train[1] or values[t] is None or values.get(u) is None:
            continue
        x = predictors(t, h, anomaly, extra, inputs, future)
        if x:
            rows.append(x)
            error.append(values[u] - damped(t))
    if not rows or len(rows) < 5 * len(rows[0]):
        return False
    b = least_squares(rows, error)
    for (s, lead, t, _), case in cases.items():
        if s == site and lead == h:
            x = predictors(t, h, anomaly, extra, inputs, future)
            if x:
                case["linear"] = damped(t) + dot(b, x)
    return True


def build(series, train, evaluate, leads, history, extra=None, inputs=(), future=()):
    terms = {d: basis(d) for d in {d for v in series.values() for d in v}}
    cases, unfitted = {}, []
    for site in sorted(series):
        values, here = series[site], {}
        fit = damping(values, *train, terms)
        first = min(values)
        for h in leads:
            for t in sorted(values):
                u = t + h * DAY
                y0, y = values[t], values.get(u)
                if t < evaluate[0] or u > evaluate[1] or (t - first).days < history - 1:
                    continue
                if y0 is None or y is None:
                    continue
                row = dict(y_true=y, persistence=y0)
                if fit:
                    row["climatology"] = dot(fit[0], terms[u])
                    row["damped"] = row["climatology"] + fit[1] ** h * (y0 - dot(fit[0], terms[t]))
                here[site, h, t, u] = row
        done = bool(fit)
        if fit and inputs:
            for h in leads:
                done &= add_linear(here, values, fit, terms, extra[site], train, inputs, future, h, site)
        if not done:
            unfitted.append(site)
        cases.update(here)
    return cases, unfitted


def join(cases, name, path):
    """Add one model. Return the missing cases and the forecasts outside the registry."""
    seen, outside = set(), 0
    for key, value in table(
        path, ("site_id", "horizon", "issue_date", "target_date", "prediction"), forecast
    ):
        if key in seen:
            raise ValueError(f"{path}: duplicate case {key[0]}, lead {key[1]}, issue {key[2]}")
        seen.add(key)
        if key not in cases:
            outside += 1
        elif value:
            cases[key][name] = value
    return sum(name not in v for v in cases.values()), outside


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("observations", type=Path)
    for name in ("--train", "--evaluate"):
        p.add_argument(name, nargs=2, type=date.fromisoformat, required=True, metavar=("FROM", "TO"))
    p.add_argument("--leads", nargs="+", type=int, default=[1, 3, 7])
    p.add_argument("--history", type=int, default=32)
    p.add_argument("--inputs", nargs="+", default=[], metavar="COLUMN")
    p.add_argument("--future", nargs="+", default=[], metavar="COLUMN")
    p.add_argument("--forecast", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--out", type=Path, default=Path("cases.csv"))
    a = p.parse_args()
    if not set(a.future) <= set(a.inputs):
        p.error("name every --future column under --inputs as well")
    try:
        series, region, extra = observations(a.observations, a.inputs)
        future = [a.inputs.index(c) for c in a.future]
        cases, unfitted = build(series, a.train, a.evaluate, a.leads, a.history, extra, range(len(a.inputs)), future)
        if unfitted:
            print("Warning: too few training data to fit every reference at", *unfitted, file=sys.stderr)
        names = []
        for item in a.forecast:
            name, path = item.split("=", 1)
            names.append(name)
            missing, outside = join(cases, name, path)
            print(f"{name}: {missing} of {len(cases)} cases have no forecast; {outside} forecasts are outside the registry")
    except ValueError as e:
        raise SystemExit(str(e))
    fields = ["y_true", "persistence", "damped", "climatology", *(["linear"] if a.inputs else []), *names]
    with a.out.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site_id", "horizon", "issue_date", "target_date", "region", *fields])
        for key, v in cases.items():
            w.writerow([*key, region[key[0]], *(v.get(c, "") for c in fields)])
    print(a.out, len(cases), "cases")


if __name__ == "__main__":
    main()

"""Matched comparisons. The independent unit is the block, never the row."""
from __future__ import annotations

import csv
import math
import random
import statistics


def _sign_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial tail, conditional on non-ties."""
    n = wins + losses
    term = total = 1
    for k in range(1, min(wins, losses) + 1):
        term = term * (n - k + 1) // k
        total += term
    return min(1.0, (2 * total) / (1 << n))


def _comparison(grid: dict, blocks: list, cases: list, name: str,
                candidate: str, margin: float) -> dict:
    deltas = [[grid[b, c][name] - grid[b, c][candidate] for c in cases]
              for b in blocks]
    paired = [statistics.fmean(row) for row in deltas]
    by_case = dict(zip(cases, map(statistics.fmean, zip(*deltas))))
    gain = statistics.fmean(paired)
    wins = sum(x > margin for x in paired)
    losses = sum(x < margin for x in paired)
    # Identical indices across controls. Each sampled block carries all cases.
    rng = random.Random(99)
    means = sorted(statistics.fmean(rng.choices(paired, k=len(blocks)))
                   for _ in range(4000))
    return {
        "mean_gain": gain, "bootstrap95": [means[99], means[3899]],
        "wins_over_margin": wins, "losses": losses, "ties": len(blocks) - wins - losses,
        "p_sign": _sign_p(wins, losses), "gain_by_case": by_case,
        "worst_leave_one_case_out": (
            (math.fsum(by_case.values()) - max(by_case.values())) / (len(cases) - 1)
            if len(cases) > 1 else None),
    }


def audit_paired(rows: list[dict], candidate: str, scope: str,
                 margin: float = 0.0) -> dict:
    """Rows contain block, case and one nonnegative error per method.

    Scope describes independent hardware runs, independent simulation seeds
    or resamples of the same data. IDs cannot prove independence.
    """
    if scope not in ("hardware", "simulation", "resampled"):
        raise ValueError("declare hardware, simulation or resampled scope")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("expected a finite nonnegative margin")
    if not rows or not isinstance(rows[0], dict):
        raise ValueError("expected paired rows")
    fields = set(rows[0])
    if not all(isinstance(k, str) and k.strip() for k in fields):
        raise ValueError("invalid column names")
    methods = sorted(fields - {"block", "case"})
    if candidate not in methods or not 2 <= len(methods) <= 16:
        raise ValueError("provide a candidate and 1 to 15 comparators")
    grid = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("inconsistent columns")
        key = tuple(str(row.get(k) if row.get(k) is not None else "").strip()
                    for k in ("block", "case"))
        if not all(key) or key in grid:
            raise ValueError("missing or duplicated block/case")
        values = {}
        for m in methods:
            if isinstance(row[m], bool) or not isinstance(row[m], (int, float, str)):
                raise ValueError("expected numeric errors")
            value = float(row[m])
            if not math.isfinite(value) or value < 0:
                raise ValueError("expected finite nonnegative errors")
            values[m] = value
        grid[key] = values
    blocks = sorted({b for b, _ in grid})
    cases = sorted({c for _, c in grid})
    if len(grid) != len(blocks) * len(cases) or not 2 <= len(blocks) <= 2000:
        raise ValueError("require a complete grid of 2 to 2000 paired blocks")
    comparisons = {m: _comparison(grid, blocks, cases, m, candidate, margin)
                   for m in methods if m != candidate}
    adjusted = 0.0
    for i, entry in enumerate(sorted(comparisons.values(), key=lambda x: x["p_sign"])):
        adjusted = max(adjusted, min(1.0, entry["p_sign"] * (len(comparisons) - i)))
        entry["p_sign_holm"] = adjusted
        if scope == "resampled":
            entry["status"] = "RESAMPLING ONLY"
        elif adjusted < .05 and entry["bootstrap95"][0] > margin and (
                entry["wins_over_margin"] > entry["losses"]):
            entry["status"] = "SUPPORTED IN PANEL"
        elif adjusted < .05 and entry["bootstrap95"][1] < margin and (
                entry["wins_over_margin"] < entry["losses"]):
            entry["status"] = "BELOW MARGIN"
        else:
            entry["status"] = "INCONCLUSIVE"
    # Every block a win still gives p = 2^(1-n), and Holm multiplies the
    # smallest by the number of controls. Above .05 no data could have
    # earned support, so INCONCLUSIVE says nothing about the candidate.
    smallest = min(1.0, len(comparisons) * 2.0 ** (1 - len(blocks)))
    return {"scope": scope, "candidate": candidate, "margin": margin,
            "blocks": len(blocks), "cases": len(cases),
            "smallest_attainable_p": smallest,
            "enough_blocks_to_support": smallest < .05,
            "mean_error": {m: statistics.fmean(r[m] for r in grid.values()) for m in methods},
            "comparisons": comparisons,
            "limits": "Conditional on these cases and declared pairing. Holm applies to "
                      "sign tests only. Mean intervals are pointwise. No certification."}


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if len(set(names)) != len(names):
            raise ValueError("duplicate CSV column")
        return list(reader)

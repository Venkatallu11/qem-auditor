"""Reconcile pinned VQE evidence without executing any upstream Python."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from qem_auditor.calibration import audit_groups
from qem_auditor.paired import audit_paired, read_csv

HERE = Path(__file__).resolve().parent
SPACINGS = "1.92 1.98 2.01 2.025 2.04 2.08".split()
PANELS = {
    "fresh": ("panel.csv", 5000, ["avg_bounded", "avg_allpop", "avg_bounded_random", "full05"]),
    "stress": ("stress.csv", 9000, ["bounded", "pop1", "random", "full075"]),
}
FIELDS = ["block", "case", "candidate", "population", "random_sign", "classical"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def hardware(root):
    def load(name):
        return json.loads((root / "vqe" / name).read_text(encoding="utf8"))

    old = load("task49_gc_hard_group_hw_submission_results.json")
    new = load("task73_hw_counts.json")
    report = load("task73_hw_analysis_results.json")
    check(report["mode"] == "hardware" and
          old["backend"] == new["backend"] == report["meta"]["backend"] == "qpu.forte-enterprise-1"
          and old["job_id"] != new["job_id"] == report["meta"]["job_id"], "job mismatch")
    slots = [f"u_{i}" for i in range(6)] + [
        f"(u{i}+u{j})" for i in range(6) for j in range(i+1, 6)]
    reused = [s + "|g3" for s in slots[:3]]
    check(old["target_slots"] == slots[:3] and old["hard_group_index"] == 3 and
          report["reused_task49"] == reused and len(old["counts_list"]) == 3, "reuse mismatch")
    expected = {s + f"|g{g}" for s in slots for g in range(4)} - set(reused)
    quality = report["data_quality"]
    check(set(new["counts"]) == expected and not quality["missing"] and
          quality["n_present"] == quality["n_required"] == report["n_circuits"] == 84,
          "incomplete circuit coverage")
    for record, tables, shots in [(old, old["counts_list"], 2000),
                                   (new, new["counts"].values(), 1100)]:
        for table in tables:
            check(all(len(k) == 5 and not (set(k) - set("01")) and type(v) is int and v >= 0
                      for k, v in table.items()) and
                  sum(table.values()) == record["shots"] == shots, "invalid hardware counts")
    points = report["point_estimate"]
    raw, locked, assisted = [points[k]["err_kcal"] for k in ("raw", "no_frame", "shared_frame")]
    check(all(math.isfinite(v) and v >= 0 for v in (raw, locked, assisted)), "invalid error")
    residuals = load("task82_hw_chi2_residual_breakdown_results.json")
    groups = {g: [] for g in range(4)}
    seen = set()
    check(residuals["job_id"] == new["job_id"], "residual provenance")
    for row in residuals["rows"]:
        key = (row["slot"], row["group"], row["label"])
        check(key not in seen and row["slot"] in slots and math.isfinite(row["resid"]),
              "invalid residual")
        seen.add(key)
        groups[row["group"]].append(row["resid"])
    fit = audit_groups(groups, fitted_parameters=15)
    pooled = fit.overall
    check(pooled.n == 732 and math.isclose(pooled.chi2_per_dof, residuals["chi2_dof"]),
          "residual fit mismatch")
    diagnostic = dict(n=pooled.n, dof=pooled.dof, chi2_per_dof=pooled.chi2_per_dof,
                      within_one_sigma=pooled.coverage[0],
                      mean_square_by_group={g: x.chi2 / x.n for g, x in fit.groups.items()},
                      caution="Shared counts correlate residuals. Descriptive only.")
    return dict(shared_frame_fit=diagnostic, fresh=81, reused=3, shots=81*1100 + 3*2000, raw=raw,
                frame_free=locked, frame_free_below_1=locked < 1,
                assisted_only=assisted, scope="archived estimates, no independent repeat")


def extract(folder, name):
    filename, start, methods = PANELS[name]
    for d in SPACINGS:
        work = folder / "work" / ("spin-" + d)
        if name == "fresh":
            controls = (work / "controls.txt").read_text().split()
            check(float(controls[0]) == float(d), "classical geometry mismatch")
        rows = read_csv(work / filename)
        check([int(row["seed"]) for row in rows] == list(range(start, start+100)), "seed mismatch")
        for row in rows:
            if name == "fresh":
                row["full05"] = controls[4]
            yield dict(zip(FIELDS, [row["seed"], d, *(row[k] for k in methods)]))


def reconcile(rows, name, upstream):
    _, start, methods = PANELS[name]
    check({(r["case"], int(r["block"])) for r in rows} ==
          {(d, seed) for d in SPACINGS for seed in range(start, start+100)}, "incomplete grid")
    report = audit_paired(rows, "candidate", "simulation")
    ref = {(r["A"], r["comparator"]): r for r in upstream
           if r["panel"] == name and r["method"] == methods[0]}
    for field, method in zip(FIELDS[3:], methods[1:]):
        comparison = report["comparisons"][field]
        for d, gain in [*comparison["gain_by_case"].items(), ("mean", comparison["mean_gain"])]:
            saved = ref[d, method]
            check(abs(gain - float(saved["mean_gain"])) <= 1e-8, f"{name} gain mismatch at {d}")
            subset = [r for r in rows if d == "mean" or r["case"] == d]
            mean = math.fsum(float(r["candidate"]) for r in subset) / len(subset)
            check(abs(mean - float(saved["mean"])) <= 1e-8, "candidate mismatch")
            if d != "mean":
                check(sum(float(r["candidate"]) < .25 for r in subset) == int(saved["passes"]),
                      "pass count mismatch")
            else:
                check(comparison["wins_over_margin"] == int(saved["wins"]), "win count mismatch")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "quantum-chemistry-vqe")
    parser.add_argument("--replay", action="store_true", help="use regenerated work directories")
    args = parser.parse_args()
    folder = args.root / "research" / "forging"
    manifest = json.loads((HERE / "sources.json").read_text())
    for path, digest in manifest["sha256"].items():
        content = (args.root / path).read_bytes()
        check(hashlib.sha256(content).hexdigest() == digest, "source changed: " + path)
    result = {"source": manifest["revision"], "H4": hardware(args.root)}
    upstream = read_csv(folder / "results" / "spin.csv")
    for name in PANELS:
        rows = list(extract(folder, name)) if args.replay else read_csv(HERE / (name + ".csv"))
        result[name] = reconcile(rows, name, upstream)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

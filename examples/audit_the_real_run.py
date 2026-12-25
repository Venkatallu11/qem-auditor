#!/usr/bin/env python3
"""The first full real-hardware run, put through the auditor.

Everything else in this repository audits a record someone wrote, or a
method running against a simulator. This audits the thing the whole
package was built for: a real quantum computer's answer to a real
chemistry question, with real money spent on it.

The run. IonQ `qpu.forte-enterprise-1`, job 01a138e7, submitted 14 Oct
2026 and finished 16 Oct after the device went offline mid-run and came
back on its own. 84 circuits: 81 new at 1,100 shots, 3 reused from an
earlier job at 2,000. Billed $3,875.29.

The claim. A shared-frame correction brings the H4 energy error from
23.84 kcal/mol down to **0.864**, which is inside chemical accuracy
(1 kcal/mol) -- a 27.6x improvement on real hardware.

The point of this file is that the claim is not certified. The first
reason is that the shared-frame correction is built from the exact
answer's own state, which the source project disclosed before the run
and an earlier version of this example failed to mention. Nothing here
needs qiskit: the inputs are residuals, three energies and a bootstrap.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qem_auditor.calibration import audit_groups, audit_residuals  # noqa: E402
from qem_auditor.cost import RATE_CARDS  # noqa: E402

FIXTURE = (Path(__file__).resolve().parent.parent / "tests" / "fixtures"
           / "ionq_full_run.json")

#: Chemical accuracy. The bar the field agreed on long before this run.
CHEMICAL_ACCURACY = 1.0

#: The forte-1 simulator rehearsal of these same 84 circuits, run before
#: the hardware and reported at this chi2/dof. Its per-residual rows
#: were not published, so only the summary figure is used. `forte-1` is
#: NOT a model of Forte Enterprise, the machine that ran the job.
REHEARSAL_CHI2_DOF = 2.68


def rule(title):
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


def main() -> int:
    run = json.loads(FIXTURE.read_text())["full_run"]
    energies = run["energies_kcal_per_mol"]
    boot = run["bootstrap"]["shared_frame"]

    rule("THE RUN")
    print(f"  job {run['job_id']} on {run['backend']}")
    reused = run["circuits"] - run["circuits_submitted"]
    print(f"  {run['circuits_submitted']} new circuits at "
          f"{run['shots_per_circuit']:,} shots plus {reused} reused, "
          f"billed ${run['cost_billed_usd']:,.2f}")
    print(f"  vendor error mitigation: {run['vendor_debiasing']}")
    print(f"  ancilla retention {run['mean_ancilla_retention']:.3f} mean, "
          f"{run['min_ancilla_retention']:.3f} worst circuit")

    rule("THE CLAIM, AT FACE VALUE")
    raw = energies["raw"]["err_kcal"]
    corrected = energies["shared_frame"]["err_kcal"]
    frame_free = energies["no_frame"]["err_kcal"]
    print(f"  raw error            {raw:8.3f} kcal/mol")
    print(f"  no-frame correction  {frame_free:8.3f}")
    print(f"  shared frame         {corrected:8.3f}   <- the claim")
    print(f"  improvement          {raw / corrected:8.1f}x")
    print(f"\n  {corrected:.3f} is inside chemical accuracy "
          f"({CHEMICAL_ACCURACY} kcal/mol). Taken alone, that is a pass.")

    rule("1. THE CORRECTION WAS GIVEN THE ANSWER")
    print("  The shared frame is built from the exact Schmidt states and its")
    print("  fit starts at the exact frame. Those come from solving the")
    print("  molecule classically, which is the answer being measured. The")
    print("  source project's own ablation: with no noise correction at all,")
    print("  that frame fit alone reads 1.017. Most of the 0.864 is the frame.")
    print()
    print("  The frame-free estimator uses less of the answer, not none of it:")
    print(f"    {raw:.2f} -> {frame_free:.2f} kcal/mol, {raw / frame_free:.1f}x "
          f"better, and {frame_free / CHEMICAL_ACCURACY:.1f}x OUTSIDE the bar")
    print("  Its circuits still prepare the known state, and its energy uses the")
    print("  exact coefficients. It tests how well a KNOWN state survives real")
    print("  noise. It does not find an unknown energy. Everything below about")
    print(f"  {corrected:.3f} is a second reason, not a rescue.")

    rule("2. EVEN SO, THE POINT ESTIMATE IS NOT THE EXPERIMENT")
    low, high = boot["err_kcal_boot_q05"], boot["err_kcal_boot_q95"]
    print(f"  bootstrap over 20 resamples: {boot['err_kcal_boot_mean']:.3f} "
          f"+- {boot['err_kcal_boot_std']:.3f} kcal/mol")
    print(f"  90% of the resampled draws land in [{low:.3f}, {high:.3f}]")
    straddles = low <= CHEMICAL_ACCURACY <= high
    print(f"\n  Does that interval straddle {CHEMICAL_ACCURACY} kcal/mol? "
          f"{'YES' if straddles else 'no'}")
    print(f"  The bootstrap MEAN ({boot['err_kcal_boot_mean']:.3f}) is on the "
          "wrong side of the bar,")
    print(f"  while the point estimate ({corrected:.3f}) is on the right one. "
          "Both are this")
    print("  run; they disagree about whether it passed.")
    print("\n  Twenty resamples of one run are not twenty runs, either.")

    rule("3. THE ERROR BARS ARE NOT THE RIGHT SIZE")
    by_group, circuits = {}, {}
    for row in run["residuals"]:
        by_group.setdefault(row["group"], []).append(row["z"])
        circuits.setdefault(row["group"], []).append(row["slot"])
    grouped = audit_groups(by_group,
                           fitted_parameters=run["fitted_parameters"],
                           clusters_by_group=circuits)
    audit = grouped.overall
    print(audit.describe())
    print("\n  By measurement group, resampling circuits:")
    for key in sorted(grouped.groups):
        one = grouped.groups[key]
        low, high = one.chi2_interval
        print(f"    group {key}  chi2/dof {one.chi2_per_dof:5.2f} "
              f"[{low:5.2f}, {high:5.2f}]  mean z {one.mean_z:+.2f}  "
              f"shift is {one.bias_share:.0%} of the mean square")
    low, high = grouped.lead_interval
    print(f"\n  Group {grouped.worst} has the largest number, but its lead over "
          f"the next is [{low:+.1f}, {high:+.1f}]:")
    print("  which group is worst is not established. Group 0 being shifted in")
    print("  one direction is the clearer lead.")

    rule("4. WHAT THE REHEARSAL CAN AND CANNOT SAY")
    print(f"  forte-1 noise model, same pipeline: chi2/dof "
          f"{REHEARSAL_CHI2_DOF:.2f}")
    print(f"  Forte Enterprise hardware:          chi2/dof "
          f"{audit.chi2_per_dof:.2f}")
    print("\n  Different noise AND a different machine, so the gap cannot be")
    print("  split into 'model error' and 'hardware surprise'. IonQ offers a")
    print("  forte-enterprise-1 model; rerunning against it is the free")
    print("  experiment that would make this comparison mean something.")
    print("  The job also ran in three windows over 46 hours, so calibration")
    print("  drift is mixed into whatever is left.")

    rule("5. WHAT THE NEXT RUN WOULD COST")
    rates = RATE_CARDS["ionq_forte"]
    ours = (run["total_one_qubit_gates"] * rates.one_qubit_usd
            + run["total_two_qubit_gates"] * rates.two_qubit_usd
            ) * run["shots_per_circuit"]
    print(f"  this card        ${ours:,.2f}")
    print(f"  IonQ billed      ${run['cost_billed_usd']:,.2f}")
    print(f"  IonQ's estimate  ${run['cost_estimate_usd']:,.2f}, "
          f"${run['cost_estimate_usd'] - run['cost_billed_usd']:.2f} too high")
    print()
    print("  Would more shots help? IF the excess scatter in section 3 is a")
    print("  fixed error that shots do not average away -- one run cannot")
    print("  prove that -- the typical per-term bar would shrink like this:")
    print()
    print(f"    {'shots/circuit':>14s}  {'cost':>11s}   bar vs now")
    unmodelled = audit.unmodelled_in_sigmas    # in units of today's shot noise
    base = (1.0 + unmodelled ** 2) ** 0.5
    for factor in (1, 4, 16):
        total = ((1.0 / factor) + unmodelled ** 2) ** 0.5
        print(f"    {run['shots_per_circuit'] * factor:14,}  "
              f"${ours * factor:10,.2f}   {total / base:.3f}x")
    print()
    print("  Under that assumption shots are a poor buy. Repeating a few")
    print("  circuits on another day tests the assumption for far less.")

    rule("THE READING")
    print("  Supported by this run:")
    print("    - the circuits run on real hardware and return sensible values")
    print(f"    - without the frame fit, the noise correction cut the error "
          f"{raw / frame_free:.1f}x")
    print()
    print("  Not supported:")
    print(f"    - chemical accuracy. The frame-free estimator reads "
          f"{frame_free:.2f}, and the")
    print(f"      one that reads {corrected:.3f} leans on the exact state.")
    print("    - a blind calculation. Every estimator here used exact input.")
    print("    - repeatability. This is one job, with no independent repeat.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())

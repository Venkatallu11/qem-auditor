# VQE evidence through Task 99

[Quantum Chemistry VQE at 7c5ec0c](https://github.com/Venkatallu11/quantum-chemistry-vqe/tree/7c5ec0c9b9962427ca406f90ba0cd5cbc2d54b5b)
is pinned under `research/quantum-chemistry-vqe`. This revision contains the
main-branch paper corrections and three follow-up commits. The gitlink keeps
all 737 upstream files available without adding provider scripts to the
installed auditor. Ordinary paired audits require only Python 3.10+.

## Run from the QEM Auditor repository root

```bash
git submodule update --init --checkout -- research/quantum-chemistry-vqe
python -m research.vqe
python -m unittest tests.test_paired
```

`--checkout` is required: the submodule is marked `update = none` so that
`pip install git+https://…` and recursive clones do not download it, and
do not break if its branch ever disappears.

The checker verifies 18 source file digests, including all twelve archived
forging result files. It reads the pinned hardware records as data. It does
not run upstream code, refit energies from counts, query providers or submit jobs.
The compact CSVs come from rerunning the VQE simulation code. To regenerate
the six matching geometries on Linux with Python 3.12, NumPy 2 and SciPy 1.17,
use a clean submodule checkout. The upstream runner replaces generated work files.

```bash
(cd research/quantum-chemistry-vqe/research/forging && python -c 'from spin_run import fresh, run; [run(d) for d in fresh]')
python -m research.vqe --replay
```

Both paths check candidate means, passes, gains and paired wins against the
upstream spin summary. The replay uses regenerated rows instead of the bundled
tables. Floating-point libraries may change seeded trajectories. The
comparison tolerance for reported means and gains is 1e-8 kcal/mol.

## Research record

* The [original work](https://github.com/Venkatallu11/quantum-chemistry-vqe/blob/7c5ec0c9b9962427ca406f90ba0cd5cbc2d54b5b/README.md)
  covers the chemistry engine, compiler cancellation, unstable extrapolation,
  PEC, selection effects, frame fitting and preflight checks. Earlier simulator
  results and bootstrap resamples cannot substitute for independent device jobs.
* **H4, Tasks 49 and 73–84.** The checker verifies 81 × 1,100 shots and
  three reused circuits × 2,000 shots, backend identity, distinct jobs and
  coverage of 21 slots × four groups. Archived absolute errors in kcal/mol
  were 23.837 raw, 3.461 frame-free and 0.864 with exact-state assistance.
  The frame-free result missed 1. The 732 shared-frame residuals with 15
  fitted parameters give χ²/dof 5.929. Only 37.0% lie within one stated
  sigma. Group 2 has the highest mean squared residual, 8.782. Shared shots
  correlate terms, so these diagnostics cannot identify the cause or justify
  scaling every uncertainty by a single factor.
* **Tasks 85–95.** [Follow-up experiments](https://github.com/Venkatallu11/quantum-chemistry-vqe/tree/7c5ec0c9b9962427ca406f90ba0cd5cbc2d54b5b/research/forging)
  separated classical refinement from hardware performance. A Krylov control
  beat the refined H4 result. H8 sign information improved reconstruction
  without a consistent energy win. Full spin-density updates gave a stronger
  classical control.
* **Tasks 96–99.** Each sampled H8 solve used 30,384 simulated shots.
  Measurements used 944 population shots plus 38 masks × 64 shots per update.
  Population controls spent all 3,376 on populations. Stress adds 2% uniform
  mixing, a synthetic perturbation. No device noise or compilation was modeled.

| Mean error (kcal/mol) | Fresh | Stress |
|---|---:|---:|
| Bounded, averaged candidate | 0.228090 | 0.228129 |
| Population | 0.232759 | 0.232542 |
| Random signs | 0.238091 | 0.237990 |
| Full classical density | 0.221974 | 0.222448 |

Each panel has six spacings and 100 seeds. Fresh uses population weight 0.75
and classical weight 0.5. Stress uses population weight 1 (best observed mean)
and classical weight 0.75. Mean gains over population remain positive after
dropping any one spacing. At 1.98 Å the candidate loses by 0.012856 fresh
and 0.018810 under stress. Test mask selection against exact selected entries
on unseen nearby spacings before increasing shot counts. These results do
not establish quantum advantage.

## Audit another experiment

Use one CSV row per independent block and case. All other columns contain
nonnegative errors in the same units, with smaller values preferred.

```bash
python -m qem_auditor paired research/stress.csv --candidate candidate --scope simulation --margin 0
```

Supply `hardware` for independent submissions, `simulation` for independent
seeds or `resampled` for draws from one dataset. The MCP function
`audit_paired(rows, candidate, scope, margin)` takes the same columns as
dictionaries. Preselect the candidate, margin and controls. The caller must
establish independence, common cases, comparable budgets and accurate labels.

* Each block contributes its average comparator error minus candidate error
  across all cases. A positive value favors the candidate. The margin is the
  smallest gain of practical interest.
* The mean interval uses 4,000 paired block bootstrap draws with fixed seed
  99. Intervals are pointwise and conditional on the cases. They can be
  unstable with few blocks. They differ from the upstream NumPy bootstrap.
* A two-sided exact sign test excludes ties at the margin and applies Holm
  correction across the controls in this call. Support requires adjusted
  p < 0.05, more wins than losses and the mean interval above the margin.
  This tests consistency of direction alongside an exploratory mean interval.
  It cannot correct for prior method selection or dependent blocks.
* `enough_blocks_to_support` is false when no outcome could have reached
  p < 0.05. One control needs 6 blocks, two need 7. INCONCLUSIVE then
  describes the experiment's size, not the candidate.
* Exit 0 means supported against every supplied comparator in this panel,
  1 means otherwise, 2 means invalid input. Resamples cannot earn support.
  No status here changes the auditor's existing certification gates.

## Readout benchmark

Run `python -m research.benchmark_readout`. For a tensor product of independent
readout channels, apply the inverse transpose to each term's local parity
factors. Identity factors stay constant. Summing corrected terms on each
observed bitstring preserves covariance. Weighted online variance avoids
subtracting two large raw moments. This optimization applies to the moments
path, not reconstruction of a whole corrected distribution.

On one Python 3.12 CPU run with 128 unique outcomes, three terms and asymmetric
calibration, median time over five batches at 16 qubits was 893 ms dense and
0.293 ms sparse. Peak traced Python allocation during one call was 11,160,937
and 1,464 bytes respectively, excluding inputs. At 12 qubits times were
25.6 and 0.231 ms. Dense histograms and many high-weight terms can change the
tradeoff. This microbenchmark does not measure end-to-end audit speed.

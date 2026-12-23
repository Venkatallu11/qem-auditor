"""Command-line entry point.

    python -m qem_auditor audit record.json
    python -m qem_auditor audit record.json --json
    python -m qem_auditor validate record.json
    python -m qem_auditor template > my_experiment.json

Exit codes are meant to be used in CI, so a claim cannot quietly regress:

    0  the record audited to CERTIFIED UNDER SCOPE
    1  audited to anything else (the reason is printed)
    2  the record could not be read at all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from . import record
from .api import Auditor
from .record import RecordError
from .schema import (
    CircuitSpec,
    Controls,
    Experiment,
    NoiseSpec,
    Outputs,
    Replicate,
    ReplicateKind,
    UncertaintyCoverage,
)
from .verdict import Verdict

EXIT_OK = 0
EXIT_NOT_CERTIFIED = 1
EXIT_BAD_RECORD = 2


def _template() -> Experiment:
    """A skeleton record with every field a reviewer would ask about,
    filled with values that are honest for a fresh experiment: controls
    unrun (None) rather than optimistically True."""
    return Experiment(
        experiment_id="my_experiment",
        claim="State exactly what is being claimed, in one sentence.",
        description="What was run, on what, with what mitigation.",
        backend="backend_name",
        shots=20_000,
        circuit=CircuitSpec(circuit_id="my_circuit", native_gate_set="",
                            n_qubits=None),
        noise=NoiseSpec(noise_model="", calibration_source=""),
        controls=Controls(),  # every control None: not yet run
        outputs=Outputs(
            raw_error_kcal=None,
            mitigated_error_kcal=None,
            replicates=[Replicate(0.0, ReplicateKind.INDEPENDENT_SUBMISSION, "draw_0")],
            uncertainty=UncertaintyCoverage(),
        ),
        notes="",
    )


def _add_store_arguments(parser) -> None:
    parser.add_argument("--store", metavar="DIR",
                        help="where to keep what past audits found "
                             "(default: $QEM_AUDITOR_STORE or ~/.qem-auditor)")
    parser.add_argument("--no-store", action="store_true",
                        help="do not read or write the corpus for this run")


def _open_store(args):
    """The store this invocation should use, or None.

    The CLI accumulates by default and the library does not: a tool that
    forgets everything between invocations is not much of a tool, and a
    library that starts writing to a home directory on import is a
    surprise. Where it is writing is printed the first time it creates
    anything, so it is visible rather than silent.
    """
    from .store import Store

    if getattr(args, "no_store", False):
        return None
    directory = getattr(args, "store", None)
    store = Store.open(directory)
    if not store.directory.exists():
        print(f"note: remembering this audit in {store.directory} "
              f"(--no-store to skip, --store DIR to move it)", file=sys.stderr)
    return store


def _budget_from(args):
    """An error budget from a calibration file, or None.

    None means no advice, which is the honest outcome of not knowing
    where the error comes from. Nothing here guesses a budget in order to
    have something to say.
    """
    path = getattr(args, "calibration", None)
    if not path:
        return None
    from .prescribe import budget_from_calibration

    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise RecordError(f"could not read calibration {path}: {e}") from e
    missing = {"two_qubit_error", "one_qubit_error", "readout_error",
               "two_qubit_gates", "one_qubit_gates", "measured_qubits",
               "shots"} - set(data)
    if missing:
        raise RecordError(
            f"calibration {path} is missing {', '.join(sorted(missing))}. "
            "Every one of these is needed to attribute the error, and a "
            "default for any of them would be a guess wearing a number's "
            "clothes.")
    return budget_from_calibration(
        two_qubit_gates=data["two_qubit_gates"],
        one_qubit_gates=data["one_qubit_gates"],
        measured_qubits=data["measured_qubits"],
        two_qubit_error=data["two_qubit_error"],
        one_qubit_error=data["one_qubit_error"],
        readout_error=data["readout_error"],
        shots=data["shots"],
        circuit_duration_s=data.get("circuit_duration_s"),
        t2_s=data.get("t2_s"))


def _render_guidance(result) -> str:
    """The half of the answer that is not a verdict.

    `report.render_console` re-derives its output from the record and so
    cannot see what the audit found in memory or what it recommends --
    which is how four working capabilities stayed invisible to everyone
    using the command line. This appends them.
    """
    parts = []
    if result.recalled is not None and not result.recalled.is_empty:
        parts.append("\nWHAT THIS REMINDS THE AUDITOR OF")
        parts.append(result.recalled.format_recollection())
    if result.consult is not None:
        parts.append("\n" + result.consult.format_consult())
    else:
        parts.append(
            "\nNO REMEDY OFFERED\n"
            "  No error budget was supplied, and one is not something this can\n"
            "  invent. Pass --calibration with your device's published error\n"
            "  rates and your own gate counts, and the verdict comes back with\n"
            "  what to do about it.")
    return "\n".join(parts)


def _cmd_analyze_or_template(args) -> int:
    import json
    if getattr(args, "template", False):
        print(json.dumps(ANALYZE_TEMPLATE, indent=2))
        return EXIT_OK
    if not args.path:
        print("error: give a JSON bundle of counts, or --template for its shape",
              file=sys.stderr)
        return EXIT_BAD_RECORD
    return _cmd_analyze(args)


def _cmd_analyze(args) -> int:
    """Read someone's hardware results and say what they support.

    The door for a person who already ran the experiment. Everything else
    here wants a circuit or a written record; this wants the counts, which
    is what a person actually has when they come back from a device.
    """
    import json

    from .results import analyse

    try:
        with open(args.path) as handle:
            bundle = json.load(handle)
    except Exception as failure:
        print(f"error: could not read {args.path}: {failure}", file=sys.stderr)
        return EXIT_BAD_RECORD

    missing = [key for key in ("measurements", "observable") if key not in bundle]
    if missing:
        print(f"error: {args.path} is missing {', '.join(missing)}. "
              "Run `qem-auditor analyze --template` for the shape.",
              file=sys.stderr)
        return EXIT_BAD_RECORD

    try:
        report = analyse(
            measurements=bundle["measurements"],
            observable=[(term["pauli"], term["coefficient"])
                        if isinstance(term, dict) else tuple(term)
                        for term in bundle["observable"]],
            calibration=bundle.get("calibration"),
            folds=bundle.get("folds"),
            claimed_uncertainty=bundle.get("claimed_uncertainty"),
            # Optional, and the only check that catches a counts table
            # which is internally perfect and wrong by a constant
            # factor. Absent, the structural checks still run.
            declared_shots=bundle.get("shots"))
    except Exception as failure:
        print(f"error: {failure}", file=sys.stderr)
        return EXIT_BAD_RECORD

    print(f"RESULTS  {args.path}")
    print(report.format_report())

    # An analysis with no known answer still leaves evidence behind: what
    # each method DID, and what it cost. One run cannot say whether that
    # was typical. A corpus of them can, which is the only claim made here.
    store = _open_store(args)
    if store is not None:
        from .corpus import encounter_from_report

        width = len(next(iter(next(iter(bundle["measurements"].values())))))
        encounter = encounter_from_report(
            report, n_qubits=width, device=bundle.get("device", "unstated"))
        print()
        print(store.corpus.report_on(encounter))
        if store.record_encounter(encounter):
            store.save()

    return EXIT_NOT_CERTIFIED if report.claim_is_impossible else EXIT_OK


ANALYZE_TEMPLATE = {
    "observable": [["ZZ", 0.4], ["XX", -0.2], ["II", -1.05]],
    # What was REQUESTED, per setting. Checked against what the counts
    # actually sum to, because those two came apart on real hardware and
    # the only visible symptom was an error bar that was too good.
    "shots": 8000,
    "measurements": {
        "ZZ": {"00": 7000, "11": 500, "01": 300, "10": 200},
        "XX": {"00": 4200, "11": 3600, "01": 100, "10": 100},
    },
    "calibration": {
        "prepared_0": {"00": 8600, "01": 600, "10": 700, "11": 100},
        "prepared_1": {"11": 8500, "10": 700, "01": 700, "00": 100},
    },
    "claimed_uncertainty": 0.05,
}


def _cmd_remember(args) -> int:
    """What the corpus holds, and what it says about one circuit.

    Exists because a corpus that silently steers recommendations and
    cannot be read is the thing this package refuses everywhere else.
    """
    from .memory import fingerprint_from_spec

    store = _open_store(args)
    if store is None:
        print("nothing to show: --no-store was given", file=sys.stderr)
        return 0
    print(store.summarise())

    if not args.circuit:
        if store.memory.cases:
            print("\n  circuits remembered, most recent last:")
            for case in store.memory.cases[-10:]:
                failed = ", ".join(case.failed_gates) or "nothing failed"
                print(f"    {case.experiment_id}: {case.verdict.value} -- {failed}")
        return 0

    try:
        exp = record.load(args.circuit)
    except RecordError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD
    print()
    print(store.memory.recall(fingerprint_from_spec(exp.circuit))
          .format_recollection())
    return 0


def _cmd_audit(args) -> int:
    try:
        exp = record.load(args.path)
    except RecordError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD

    store = _open_store(args)
    try:
        budget = _budget_from(args)
    except RecordError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD

    result = Auditor(store=store).audit(
        exp, budget=budget,
        symmetry_available=getattr(args, "symmetry", False))
    if store is not None:
        store.save()

    if args.json:
        print(json.dumps({
            "experiment_id": exp.experiment_id,
            "verdict": result.verdict.name,
            "verdict_text": result.verdict.value,
            "licence": result.claim.licence,
            "gates": [{"name": g.name, "passed": g.passed, "reason": g.reason}
                      for g in result.report.gate_results],
            "integrity_violations": result.report.integrity_violations,
            "failure_modes": [{"mode": d.mode.name, "confidence": d.confidence,
                               "evidence": d.evidence, "remedy": d.remedy}
                              for d in result.analysis.diagnoses],
            "not_established": result.claim.not_established,
            "next_experiment": (
                {"description": result.next_experiment.description,
                 "cost_usd": result.next_experiment.cost_usd}
                if result.next_experiment else None),
            "prescriptions": ([
                {"action": p.action, "because": p.because,
                 "best_case": p.best_case}
                for p in result.consult.prescriptions]
                if result.consult else None),
            "will_not_help": ([{"method": n, "why": w}
                               for n, w in result.consult.will_not_help]
                              if result.consult else None),
            "recalled": ({"seen_before": [c.experiment_id
                                          for c in result.recalled.seen_before],
                          "similar": [c.experiment_id
                                      for c, _ in result.recalled.resembling],
                          "check_first": [n for n, _, _ in
                                          result.recalled.check_first]}
                         if result.recalled and not result.recalled.is_empty
                         else None),
        }, indent=2))
    elif args.html:
        from .report import render_console, render_html

        print(render_console(exp))
        print(_render_guidance(result))
        Path(args.html).write_text(render_html(exp))
        print(f"\nwrote {args.html}")
    else:
        from .report import render_console

        print(render_console(exp))
        print(_render_guidance(result))

    return EXIT_OK if result.verdict is Verdict.CERTIFIED_UNDER_SCOPE else EXIT_NOT_CERTIFIED


def _cmd_validate(args) -> int:
    try:
        exp = record.load(args.path)
    except RecordError as e:
        print(f"invalid: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD
    from .integrity import integrity_violations

    violations = integrity_violations(exp)
    if violations:
        print(f"{exp.experiment_id}: {len(violations)} integrity violation(s)",
              file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return EXIT_BAD_RECORD
    print(f"{exp.experiment_id}: record is well-formed and internally consistent")
    return EXIT_OK


def _load_module(path: str):
    """Load a user's Python file so their circuit and pipeline are audited
    as they actually wrote them.

    This executes the file. That is inherent to auditing a real pipeline --
    a mitigation function has to run to be tested -- and it is the user's
    own code, but it is worth stating rather than leaving quiet.
    """
    import importlib.util

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {p}")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {p} as a Python module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cmd_check(args) -> int:
    """Audit a circuit directly. The front door."""
    from .templates import CHECK_TEMPLATE

    if args.template:
        print(CHECK_TEMPLATE)
        return EXIT_OK
    if not args.path:
        print("error: give a Python file, or --template for a starting point",
              file=sys.stderr)
        return EXIT_BAD_RECORD
    try:
        module = _load_module(args.path)
    except Exception as e:
        print(f"error: could not load {args.path}: {e}", file=sys.stderr)
        # The first thing a new reader does is follow the quick start, and
        # the template it prints defines its circuit with qiskit -- which
        # the dependency-free core install does not have. "No module named
        # 'qiskit'" is a true error and a useless one at that moment, so
        # it carries the remedy.
        if isinstance(e, ImportError) and "qiskit" in str(e):
            print('       the starting template builds its circuit with qiskit: '
                  'pip install -e ".[adapters]"', file=sys.stderr)
        return EXIT_BAD_RECORD

    circuit = getattr(module, "circuit", None)
    if circuit is None:
        print(f"error: {args.path} defines no `circuit`. Run "
              f"`qem-auditor check --template > my_circuit.py` for a starting point.",
              file=sys.stderr)
        return EXIT_BAD_RECORD

    from .api import Auditor
    from .report import render_console, render_html

    adapter = None
    try:
        from .adapters.qiskit_adapter import QiskitAdapter

        adapter = QiskitAdapter()
    except Exception as e:
        print(f"note: qiskit unavailable ({e}); nothing can be executed, so every "
              f"control is reported as not run", file=sys.stderr)

    result = Auditor(adapter=adapter).verify(
        circuit=circuit,
        observable=getattr(module, "observable", None),
        mitigator=getattr(module, "mitigator", None),
        submitted_circuit=getattr(module, "submitted_circuit", None),
        amplified_circuit=getattr(module, "amplified_circuit", None),
        claim=getattr(module, "claim", ""),
        backend=getattr(module, "backend", "unspecified"),
        shots=getattr(module, "shots", 20_000),
        replicate_errors=getattr(module, "replicate_errors", ()),
    )

    print(render_console(result.experiment))
    if result.measurements:
        print()
        print("EXECUTED BY THE AUDITOR")
        for m in result.measurements:
            mark = "PASS" if m.passed is True else "FAIL" if m.passed is False else "N/A"
            print(f"  [{mark}] {m.control}: {m.detail}")
    if result.outside_scope:
        print()
        print("OUTSIDE WHAT THIS CHECK CAN ESTABLISH")
        for name, why in result.outside_scope:
            print(f"  {name}: {why}")

    if args.html:
        Path(args.html).write_text(render_html(result.experiment))
        print(f"\nwrote {args.html}")
    if args.save:
        record.save(result.experiment, args.save)
        print(f"wrote {args.save}")

    return EXIT_OK if result.passed else EXIT_NOT_CERTIFIED


def _cmd_investigate(args) -> int:
    """Hand it a record; it audits, attacks, and decides when to stop."""
    try:
        exp = record.load(args.path)
    except RecordError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD
    from .agent import AuditAgent
    from .llm import LLMError, provider_from_env
    from .report import render_console, render_html

    try:
        provider = provider_from_env()
    except LLMError as e:
        print(f"note: {e}", file=sys.stderr)
        provider = None

    adapter = None
    if args.qiskit:
        try:
            from .adapters.qiskit_adapter import QiskitAdapter

            adapter = QiskitAdapter()
        except Exception as e:  # qiskit missing or unusable
            print(f"note: qiskit adapter unavailable ({e}); attacks needing it "
                  f"will be reported as not run", file=sys.stderr)

    agent = AuditAgent(adapter=adapter, provider=provider,
                       max_rounds=args.max_rounds, budget_usd=args.budget)
    investigation = agent.investigate(exp)
    investigation.print_investigation()
    print()
    print(render_console(exp, investigation))

    if args.html:
        Path(args.html).write_text(render_html(exp, investigation))
        print(f"\nwrote {args.html}")
    from .verdict import Verdict as _V

    return EXIT_OK if investigation.verdict is _V.CERTIFIED_UNDER_SCOPE \
        else EXIT_NOT_CERTIFIED


def _cmd_attack(args) -> int:
    """What would falsify this claim, and what has it not been subjected to?"""
    try:
        exp = record.load(args.path)
    except RecordError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD
    plan = Auditor().attack(exp)
    if args.json:
        print(json.dumps({
            "experiment_id": exp.experiment_id,
            "attacks": [{
                "id": a.attack_id,
                "transformation": a.transformation,
                "targets": a.targets.name,
                "description": a.description,
                "measures": a.prediction.statistic,
                "if_genuine": a.prediction.if_genuine,
                "if_artifact": a.prediction.if_artifact,
                "discrimination": a.discrimination,
                "executable": a.executable,
                "cost_usd": a.cost_usd,
            } for a in plan.attacks],
            "skipped": [{"transformation": n, "why": w} for n, w in plan.skipped],
        }, indent=2))
    else:
        plan.print_plan()
    # Untested attack surface is not a pass.
    return EXIT_OK if not plan.attacks else EXIT_NOT_CERTIFIED


def _cmd_blind(args) -> int:
    """Audit without seeing the outcome, then reveal and score."""
    try:
        exp = record.load(args.path)
    except RecordError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_RECORD
    from .blind import BlindChallenge, auto_decide

    challenge = BlindChallenge(exp)
    decision = auto_decide(challenge.blinded)
    challenge.decide(decision)
    print(f"blind decision: {decision.reasoning}")
    print("evidence it says is still required:")
    for item in decision.required_evidence:
        print(f"  - {item}")
    result = challenge.reveal()
    print()
    print(result.describe())
    return EXIT_OK if result.correct else EXIT_NOT_CERTIFIED


POSTMORTEM_TEMPLATE = {
    "_comment": "An IonQ job record as saved from the jobs API, or an IBM "
                "Estimator options mapping. Both are read; neither is "
                "guessed at.",
    "job_id": "example",
    "backend": "qpu.forte-enterprise-1",
    "shots": 2000,
    "counts": {"00000": 1100, "00001": 500, "00011": 400},
    "raw_job_metadata": {
        "id": "example",
        "backend": "qpu.forte-enterprise-1",
        "shots": 2000,
        "stats": {"gate_counts": {"1q": 120, "2q": 11}},
        "output": {
            "compilation": {"gate_basis": "ZZ"},
            "error_mitigation": {"debiasing": False,
                                 "symmetry_verification": {"applied": False}},
        },
    },
}


def _cmd_postmortem(args) -> int:
    """Read a real job the way someone holding one would."""
    if getattr(args, "template", False):
        print(json.dumps(POSTMORTEM_TEMPLATE, indent=2))
        return EXIT_OK
    if not args.path:
        print("error: give a job record, or --template for its shape",
              file=sys.stderr)
        return EXIT_BAD_RECORD

    from .cost import RATE_CARDS, affordable_methods
    from .counts import check_counts
    from .vendor import (cross_check, cross_check_ibm, ibm_estimator_mitigation,
                         ionq_job)

    try:
        with open(args.path) as handle:
            record = json.load(handle)
    except Exception as failure:
        print(f"error: could not read {args.path}: {failure}", file=sys.stderr)
        return EXIT_BAD_RECORD

    # Which vendor's record is this? Decided by the shape it actually
    # has rather than by a flag the caller has to remember, and refused
    # by name when it is neither.
    is_ionq = any(key in record for key in
                  ("raw_job_metadata", "parent_raw_job_metadata", "counts_list")) \
        or ("counts" in record and "backend" in record)
    is_ibm = any(key in record for key in
                 ("resilience_level", "resilience", "twirling"))
    if not (is_ionq or is_ibm):
        print(f"error: {args.path} is neither an IonQ job record (needs "
              "`raw_job_metadata`, or `counts` and `backend`) nor an IBM "
              "Estimator options mapping (needs `resilience_level`, "
              "`resilience` or `twirling`). Run `qem-auditor postmortem "
              "--template` for a shape that is read.", file=sys.stderr)
        return EXIT_BAD_RECORD

    problems = 0
    print(f"POST-MORTEM  {args.path}")

    if is_ibm:
        mitigation = ibm_estimator_mitigation(record)
        print("\n  what the SERVICE applies:")
        print(mitigation.describe())
        for found in cross_check_ibm(mitigation,
                                     claims_unmitigated=args.claims_unmitigated):
            problems += 1
            print("\n  " + found.describe().strip())
        return EXIT_NOT_CERTIFIED if problems else EXIT_OK

    job = ionq_job(record)
    print("\n  what the VENDOR records:")
    print(job.describe())

    if job.counts:
        report = check_counts({"measured": job.counts},
                              declared_shots=job.shots or None)
        print("\n  the raw counts:")
        print("  " + report.describe().replace("\n", "\n  "))
        problems += len(report.problems)

    for found in cross_check(
            job, claims_unmitigated=args.claims_unmitigated,
            declared_one_qubit_gates=args.one_qubit_gates,
            declared_two_qubit_gates=args.two_qubit_gates):
        problems += 1
        print("\n  " + found.describe().strip())

    # The vendor's EXECUTED counts win here, and the flags are only a
    # fallback for a record that states none. The flags mean "as
    # written", and cost is charged per executed gate per shot -- so
    # preferring them would price the circuit the submitter drew rather
    # than the one the machine ran and billed for. This had it the
    # wrong way round and priced 20 one-qubit gates for a job whose own
    # record says it executed 120.
    one_q = job.one_qubit_gates or args.one_qubit_gates
    two_q = job.two_qubit_gates or args.two_qubit_gates
    if args.budget and one_q and two_q:
        print("\n  what the next run costs:")
        print(affordable_methods(
            list(_POSTMORTEM_METHODS), budget_usd=args.budget,
            shots=args.shots or job.shots or 1000,
            one_qubit_gates=one_q, two_qubit_gates=two_q,
            rates=RATE_CARDS["ionq_forte"]).describe())
    elif args.budget:
        print("\n  no gate counts to price with: the job record states none, "
              "and none were passed with --one-qubit-gates/--two-qubit-gates")

    return EXIT_NOT_CERTIFIED if problems else EXIT_OK


#: Priced by default. Enough to show the shape of the trade without
#: printing the whole catalogue at someone who asked about one job.
_POSTMORTEM_METHODS = (
    "unmitigated",
    "symmetry verification (post-selection)",
    "readout error mitigation (REM)",
    "zero-noise extrapolation (ZNE)",
    "Clifford data regression (CDR)",
    "probabilistic error cancellation (PEC)",
)


def _cmd_template(args) -> int:
    print(record.dumps(_template()))
    return EXIT_OK


def _cmd_paired(args) -> int:
    from .paired import audit_paired, read_csv
    try:
        result = audit_paired(read_csv(args.file), args.candidate, args.scope, args.margin)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        print(f"Invalid paired panel: {exc}", file=sys.stderr)
        return EXIT_BAD_RECORD
    supported = all(c["status"] == "SUPPORTED IN PANEL"
                    for c in result["comparisons"].values())
    return EXIT_OK if supported else EXIT_NOT_CERTIFIED


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qem-auditor",
        description="Audit a quantum error-mitigation claim against its evidence.")
    sub = parser.add_subparsers(dest="command", required=True)

    paired = sub.add_parser("paired", help="compare methods within matched blocks")
    paired.add_argument("file")
    paired.add_argument("--candidate", required=True)
    paired.add_argument("--scope", required=True,
                        choices=("hardware", "simulation", "resampled"))
    paired.add_argument("--margin", type=float, default=0.0)
    paired.set_defaults(func=_cmd_paired)

    p_check = sub.add_parser(
        "check", help="audit a circuit directly -- the front door")
    p_check.add_argument("path", nargs="?",
                         help="a Python file defining `circuit` (and optionally "
                              "observable, mitigator, submitted_circuit, claim)")
    p_check.add_argument("--template", action="store_true",
                         help="print a starting-point file and exit")
    p_check.add_argument("--html", metavar="PATH",
                         help="also write a self-contained HTML report")
    p_check.add_argument("--save", metavar="PATH",
                         help="also save the derived experiment record as JSON")
    p_check.set_defaults(func=_cmd_check)

    p_audit = sub.add_parser("audit", help="audit an experiment record")
    p_audit.add_argument("path", help="path to a JSON experiment record")
    p_audit.add_argument("--json", action="store_true",
                         help="emit machine-readable output")
    p_audit.add_argument("--html", metavar="PATH",
                         help="also write a self-contained HTML report")
    p_audit.add_argument("--calibration", metavar="PATH",
                         help="device error rates and gate counts, as JSON; "
                              "turns the verdict into a remedy")
    p_audit.add_argument("--symmetry", action="store_true",
                         help="this state obeys a symmetry checkable in the "
                              "measured basis, so post-selection is available")
    _add_store_arguments(p_audit)
    p_audit.set_defaults(func=_cmd_audit)

    p_validate = sub.add_parser(
        "validate", help="check a record is readable and self-consistent, without auditing")
    p_validate.add_argument("path")
    p_validate.set_defaults(func=_cmd_validate)

    p_attack = sub.add_parser(
        "attack", help="propose falsification experiments for a claim")
    p_attack.add_argument("path")
    p_attack.add_argument("--json", action="store_true")
    p_attack.set_defaults(func=_cmd_attack)

    p_inv = sub.add_parser(
        "investigate",
        help="run the audit loop autonomously: audit, attack, execute, repeat")
    p_inv.add_argument("path")
    p_inv.add_argument("--max-rounds", type=int, default=4)
    p_inv.add_argument("--budget", type=float, default=None,
                       help="spending cap in USD for executable attacks")
    p_inv.add_argument("--qiskit", action="store_true",
                       help="use the Qiskit adapter to execute attacks")
    p_inv.add_argument("--html", metavar="PATH",
                       help="also write a self-contained HTML report")
    p_inv.set_defaults(func=_cmd_investigate)

    p_blind = sub.add_parser(
        "blind", help="audit the record with its outcome hidden, then reveal")
    p_blind.add_argument("path")
    p_blind.set_defaults(func=_cmd_blind)

    p_remember = sub.add_parser(
        "remember",
        help="show what past audits found, and what they found it in")
    p_remember.add_argument("--circuit", metavar="PATH",
                            help="a record whose circuit to recall against; "
                                 "without one, summarise the whole corpus")
    _add_store_arguments(p_remember)
    p_remember.set_defaults(func=_cmd_remember)

    p_analyze = sub.add_parser(
        "analyze",
        help="audit measurement counts you already have -- the hardware door")
    p_analyze.add_argument("path", nargs="?",
                           help="a JSON bundle of counts; omit with --template")
    p_analyze.add_argument("--template", action="store_true",
                           help="print an example bundle to fill in")
    _add_store_arguments(p_analyze)
    p_analyze.set_defaults(func=_cmd_analyze_or_template)

    p_post = sub.add_parser(
        "postmortem",
        help="read a real hardware job: its counts, what the vendor did to "
             "them, and what the next run costs")
    p_post.add_argument("path", nargs="?",
                        help="an IonQ job record or IBM Estimator options; "
                             "omit with --template")
    p_post.add_argument("--template", action="store_true",
                        help="print an example record to fill in")
    p_post.add_argument("--claims-unmitigated", action="store_true",
                        help="you believe this run is an unmitigated "
                             "baseline; check that against the vendor")
    p_post.add_argument("--one-qubit-gates", type=int, default=None,
                        help="one-qubit gates as WRITTEN, to compare against "
                             "what the vendor says executed")
    p_post.add_argument("--two-qubit-gates", type=int, default=None)
    p_post.add_argument("--budget", type=float, default=None,
                        help="price the methods against this budget, in USD")
    p_post.add_argument("--shots", type=int, default=None,
                        help="shots to price for (default: the job's own)")
    p_post.set_defaults(func=_cmd_postmortem)

    p_template = sub.add_parser("template", help="print a blank record to fill in")
    p_template.set_defaults(func=_cmd_template)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        # `qem-auditor postmortem job.json | head` closes the pipe while
        # we are still writing, and the default behaviour is a traceback
        # on a command that did nothing wrong. People pipe these outputs
        # into head and less constantly; a stack trace there looks like a
        # crash in the tool.
        #
        # stdout is redirected to devnull before returning so the
        # interpreter's own flush at exit does not raise again and print
        # "Exception ignored" over the top.
        try:
            sys.stdout.close()
        finally:
            os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

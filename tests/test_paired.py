import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from qem_auditor.cli import main
from qem_auditor.estimation import EstimationError
from qem_auditor.paired import _sign_p, audit_paired, read_csv
from qem_auditor.results import corrected_moments
from qem_auditor.service import TOOLS
from research.benchmark_readout import dense, workload
from research.vqe import HERE


class Readout(unittest.TestCase):
    def test_random_asymmetric_calibrations(self):
        rng = random.Random(42)
        for width in range(1, 9):
            for _ in range(25):
                model = []
                for q in range(width):
                    a, b = rng.uniform(.75, 1), rng.uniform(0, .25)
                    model.append(((a, b), (1-a, 1-b)))
                counts = {format(rng.randrange(2**width), f"0{width}b"): rng.randint(1, 30)
                          for _ in range(15)}
                terms = [(rng.uniform(-1, 1), rng.choices(range(width), k=i))
                         for i in range(6)]
                expected = dense(counts, terms, model)
                actual = corrected_moments(counts, terms, model)
                for x, y in zip(actual, expected):
                    self.assertAlmostEqual(x, y, places=9)

    def test_wide_sparse(self):
        args = workload(128)
        self.assertGreater(corrected_moments(*args)[1], 0)

    def test_invalid(self):
        model = [((1, 0), (0, 1))]
        for table in [{"00": 1}, {"x": 1}, {"0": -1, "1": 2}, {"0": 0}]:
            with self.assertRaises(EstimationError):
                corrected_moments(table, [(1, [0])], model)
        for matrix in [((.5, .5), (.5, .5)), ((.5, 0), (0, 1))]:
            with self.assertRaises(EstimationError):
                corrected_moments({"0": 1}, [], [matrix])


class Panel(unittest.TestCase):
    rows = [dict(block=i, case=c, test=1, baseline=2) for i in range(10) for c in "ab"]

    def test_blocks_not_rows(self):
        out = TOOLS["audit_paired"](self.rows, "test", "simulation")
        self.assertEqual(out["blocks"], 10)
        stats = out["comparisons"]["baseline"]
        self.assertEqual(stats["p_sign"], 2/1024)
        self.assertEqual(stats["status"], "SUPPORTED IN PANEL")
        self.assertEqual(stats["bootstrap95"], [1, 1])
        self.assertEqual(out, audit_paired(self.rows[::-1], "test", "simulation"))

    def test_no_replication_from_bootstrap(self):
        result = audit_paired(self.rows, "test", "resampled")
        self.assertEqual(result["comparisons"]["baseline"]["status"], "RESAMPLING ONLY")

    def test_ties_and_margin(self):
        result = audit_paired(self.rows, "test", "hardware", 1)
        self.assertEqual(result["comparisons"]["baseline"]["status"], "INCONCLUSIVE")
        self.assertEqual(_sign_p(0, 0), 1)
        self.assertAlmostEqual(_sign_p(1, 9), 22/1024)

    def test_multiplicity(self):
        rows = [dict(r, second=2) for r in self.rows[:12]]
        out = audit_paired(rows, "test", "simulation")
        self.assertEqual(out["comparisons"]["second"]["p_sign_holm"], .0625)
        self.assertEqual(out["comparisons"]["second"]["status"], "INCONCLUSIVE")

    def test_too_few_blocks_is_not_a_verdict_on_the_candidate(self):
        """Five of five wins is p = .0625: nothing could have passed."""
        five = [r for r in self.rows if r["block"] < 5]
        out = audit_paired(five, "test", "hardware")
        self.assertFalse(out["enough_blocks_to_support"])
        self.assertEqual(out["smallest_attainable_p"], .0625)
        self.assertEqual(out["comparisons"]["baseline"]["p_sign_holm"], .0625)
        six = [r for r in self.rows if r["block"] < 6]
        out = audit_paired(six, "test", "hardware")
        self.assertTrue(out["enough_blocks_to_support"])
        self.assertEqual(out["comparisons"]["baseline"]["status"], "SUPPORTED IN PANEL")
        # A second control needs a seventh block.
        out = audit_paired([dict(r, second=2) for r in six], "test", "hardware")
        self.assertFalse(out["enough_blocks_to_support"])

    def test_incomplete_duplicate_bad_values(self):
        for rows in [[], self.rows[:-1], self.rows + self.rows[:1],
                     *[[dict(self.rows[0], test=v)] + self.rows[1:]
                       for v in ("nan", "inf", -1, True, None)]]:
            with self.assertRaises(ValueError):
                audit_paired(rows, "test", "simulation")

    def test_duplicate_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("block,case,a,a\n")
            with self.assertRaises(ValueError):
                read_csv(path)

    def test_vqe_cli(self):
        for name, gain in [("stress", .00441270), ("fresh", .00466884)]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(["paired", str(HERE / (name + ".csv")),
                             "--candidate", "candidate", "--scope", "simulation"])
            self.assertEqual(code, 1)
            results = json.loads(buf.getvalue())["comparisons"]
            self.assertAlmostEqual(results["population"]["mean_gain"], gain)
            self.assertLess(results["population"]["gain_by_case"]["1.98"], 0)
            self.assertGreater(results["population"]["worst_leave_one_case_out"], 0)
            self.assertEqual(results["classical"]["status"], "BELOW MARGIN")

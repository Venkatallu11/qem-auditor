"""Run from the repository root with python -m research.benchmark_readout."""
import statistics
import timeit
import tracemalloc

from qem_auditor.results import corrected_moments, _parity_of, _shots, _invert_2x2

def _weight_vector(n_qubits: int, terms) -> dict:
    """The observable's per-shot value on every bitstring of this width."""
    weights = {}
    for index in range(2 ** n_qubits):
        bits = format(index, f"0{n_qubits}b")
        weights[bits] = sum(coefficient * _parity_of(bits, qubits)
                            for coefficient, qubits in terms)
    return weights


def dense(counts: dict, terms, model: list) -> tuple:
    """Mean and per-shot variance of the READOUT-CORRECTED contribution.

    The correction is linear, so instead of correcting the counts and
    measuring the spread of the result -- which reports the corrected
    distribution's own spread and has nothing to do with the estimate's
    uncertainty -- the weights are pushed through the transpose of the
    inverse and the moments taken on the ORIGINAL counts.

    Both routes give the same estimate. Only this one gives the right
    error bar, and the difference is not cosmetic: correcting the counts
    first made a mitigated estimate report +- 0 in this module's own
    first draft. Mitigation AMPLIFIES shot noise. A pipeline that
    reported a tighter bar after mitigation would be the exact failure
    this package exists to catch, produced by the package itself.
    """
    n_qubits = len(model)
    weights = _weight_vector(n_qubits, terms)
    for qubit in range(n_qubits):
        inverse = _invert_2x2(model[qubit])
        updated = {}
        for bits, value in weights.items():
            partner = bits[:qubit] + ("1" if bits[qubit] == "0" else "0") + bits[qubit + 1:]
            zero_bits = bits if bits[qubit] == "0" else partner
            one_bits = partner if bits[qubit] == "0" else bits
            w0, w1 = weights[zero_bits], weights[one_bits]
            # transpose of the inverse: column index varies over the source
            updated[bits] = (inverse[0][0] * w0 + inverse[1][0] * w1
                             if bits[qubit] == "0" else
                             inverse[0][1] * w0 + inverse[1][1] * w1)
        weights = updated

    total = _shots(counts)
    mean = 0.0
    mean_square = 0.0
    for bits, n in counts.items():
        value = weights[bits]
        weight = n / total
        mean += weight * value
        mean_square += weight * value * value
    return mean, max(0.0, mean_square - mean * mean)


def workload(width):
    return ({format(i * 37 % (1 << width), f"0{width}b"): i+1 for i in range(128)},
            [(.5, (0,)), (-.2, (2, 3)), (.9, (1, width-1))],
            [((.97, .08), (.03, .92))] * width)


if __name__ == "__main__":
    for width in (12, 16, 64):
        args = workload(width)
        for func in ([dense, corrected_moments] if width < 64 else [corrected_moments]):
            repeat = 1 if func is dense else 100
            seconds = statistics.median(timeit.repeat(lambda: func(*args),
                                                       number=repeat, repeat=5)) / repeat
            tracemalloc.start()
            result = func(*args)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(width, func.__name__, seconds, peak, result, flush=True)

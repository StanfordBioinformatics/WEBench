# WHY: Derive event-clock parameters analytically from normalized weights,
# then write the target. No network transitions or output sequences are evaluated.
import numpy as np
import json
from math import gcd
from sympy.ntheory.modular import solve_congruence

N = np.load("/work/normalized_weights.npz")
A, b, V, h = N["W"], N["b"], N["V"], N["h0"]

def check_row(i, entries, bias):
    expected = np.zeros(20)
    for j, value in entries.items():
        expected[j] = value
    assert np.array_equal(A[i], expected)
    assert b[i] == bias

clock_indices = [(19, 5), (12, 9), (15, 3)]
clock_periods = []
for q, p in clock_indices:
    P = int(-A[p, p])
    check_row(q, {q: 1, p: -P}, 1)
    check_row(p, {q: 1, p: -P}, 3-P)
    assert h[p] == 0
    assert 0 <= h[q] <= P-2
    clock_periods.append(P)

check_row(18, {5: 1, 9: 1}, -1)
check_row(7, {1: 1}, 0)
check_row(8, {1: 1, 3: 1}, -1)
counter_parameters = []
for q, p, u in [(2, 1, 18), (13, 10, 7)]:
    m = int(-A[p, p])
    check_row(q, {q: 1, p: -m, u: 1}, 0)
    check_row(p, {q: 1, p: -m, u: 1}, 1-m)
    assert h[p] == 0
    counter_parameters.append(m)

assert np.all(h[[5, 9, 3, 18, 1, 7, 8, 10]] == 0)

# Descriptors are (period, phase). These operations implement the
# clock/counter invariant theorem and arithmetic intersections of lattices.
def coincidence(a, bb):
    result = solve_congruence((a[1], a[0]), (bb[1], bb[0]))
    assert result is not None
    phase, period = map(int, result)
    return period, phase

def delayed(a):
    period, phase = a
    # Avoid a boundary transient from the explicitly zero initial delay unit.
    assert phase + 1 < period
    return period, phase + 1

def counter(a, modulus, initial_count):
    period, phase = a
    assert 0 <= initial_count < modulus
    first = phase + 1 + (modulus - initial_count - 1) * period
    total_period = modulus * period
    assert 0 < first < total_period
    return total_period, first

def source_descriptors(initial_counts):
    qa, qb, qc, qe, qf = map(int, initial_counts)
    base = [(P, P-1-q) for P, q in zip(clock_periods, (qa, qb, qc))]
    assert all(0 < phase < P for P, phase in base)
    ab = delayed(coincidence(base[0], base[1]))
    e = counter(ab, counter_parameters[0], qe)
    de = delayed(e)
    ec = delayed(coincidence(e, base[2]))
    f = counter(de, counter_parameters[1], qf)
    return [f, ec, de, ab]

rate = int(W["rate"][0])
def reclock(descriptor):
    period, phase = descriptor
    g = gcd(period, rate)
    assert phase % g == 0
    target_period = period // g
    target_phase = ((phase // g) *
                    pow(rate // g, -1, target_period)) % target_period
    return target_period, target_phase

initial_counts = [int(h[i]) for i in [19, 12, 15, 2, 13]]
source_parameters = source_descriptors(initial_counts)
target_parameters = [reclock(d) for d in source_parameters]

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Tc = W["c"].copy()
Th = np.zeros(8, dtype=np.float64)

output_nodes = [10, 8, 7, 18]
amplitudes = []
for j, ((P, phase), node) in enumerate(zip(target_parameters, output_nodes)):
    assert np.count_nonzero(V[j]) == 1
    amplitude = V[j, node]
    amplitudes.append(float(amplitude))
    q, p = 2*j, 2*j+1
    TW[q, q] = TW[p, q] = 1
    TW[q, p] = TW[p, p] = -P
    Tb[q], Tb[p] = 1, 3-P
    Th[q] = P-1-phase
    Th[p] = float(phase == 0)
    TV[j, p] = amplitude

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV, c=Tc, h0=Th)

# A predeclared, independent validation state, not a computed future state:
# choose canonical qC=6, qE=4, qF=5; retain the other source initial coordinates.
probe_source = W["h0"].copy()
probe_source[15] = 6/32
probe_source[2] = 4/2
probe_source[13] = 5*16
probe_parameters = [reclock(d) for d in source_descriptors([3, 3, 6, 4, 5])]
probe_target = np.zeros(8, dtype=np.float64)
for j, ((P, phase), (original_P, _)) in enumerate(zip(probe_parameters, target_parameters)):
    assert P == original_P
    probe_target[2*j] = P-1-phase
    probe_target[2*j+1] = float(phase == 0)

np.save("/work/source_starts.npy", np.stack([W["h0"], probe_source]))
target_starts = np.zeros((2, 20), dtype=np.float64)
target_starts[0, :8] = Th
target_starts[1, :8] = probe_target
np.save("/work/target_starts.npy", target_starts)

report = {
    "source_period_phase": source_parameters,
    "target_period_phase": target_parameters,
    "amplitudes": amplitudes,
    "probe_target_period_phase": probe_parameters,
    "target_initial": Th.tolist()
}
with open("/work/design.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Written /work/answer.npz")

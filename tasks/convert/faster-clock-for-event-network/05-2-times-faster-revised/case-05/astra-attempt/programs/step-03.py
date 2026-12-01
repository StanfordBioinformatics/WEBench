# WHY: Compile the source's symbolic clock/counter mechanism into four
# independent reclocked pulse generators. Only weight algebra and integer
# congruences are used; no outputs or hidden trajectories are evaluated.
import numpy as np
import json
from math import gcd
from sympy.ntheory.modular import solve_congruence

a = np.load("/work/normalized_source.npz")
M, d, z = a["W"], a["b"], a["h0"]

def require_row(i, entries, bias):
    expected = np.zeros(17)
    for j, value in entries.items():
        expected[j] = value
    assert np.array_equal(M[i], expected)
    assert d[i] == bias

def clock(x, p):
    P = int(-M[x, p])
    require_row(x, {x: 1, p: -P}, 1)
    require_row(p, {x: 1, p: -P}, 3-P)
    assert z[p] == 0 and 0 <= z[x] < P-1
    return P, P-1-int(z[x])

def delay(stream):
    P, phase = stream
    assert phase+1 < P
    return P, phase+1

def coincidence_delay(left, right):
    P1, phase1 = left
    P2, phase2 = right
    residue, period = map(int, solve_congruence((phase1, P1), (phase2, P2)))
    # Ensures the first coincidence is not before either stream begins,
    # and the delayed result requires no special initial transient.
    assert residue >= max(phase1, phase2)
    assert residue+1 < period
    return period, residue+1

def event_counter(stream, x, p, event):
    L, phase = stream
    K = int(-M[x, p])
    require_row(x, {x: 1, p: -K, event: 1}, 0)
    require_row(p, {x: 1, p: -K, event: 1}, 1-K)
    m = int(z[x])
    assert z[p] == 0 and 0 <= m < K and L > 1
    # K-m arrivals cause the first firing; the update adds one step.
    new_phase = phase + (K-m-1)*L + 1
    assert 0 < new_phase < K*L
    return K*L, new_phase

A = clock(2, 4)
B = clock(15, 13)
E = clock(16, 14)
require_row(7, {13: B[0], 15: -1}, 0)
require_row(9, {14: E[0], 16: -1}, 0)
require_row(10, {4: 1, 7: 1}, -1)
require_row(11, {0: 1}, 0)
require_row(8, {5: 1, 9: 1}, -1)
assert np.all(z[[7, 9, 10, 11, 8]] == 0)

event = coincidence_delay(A, delay(B))
C = event_counter(event, 12, 0, 10)
delayed_C = delay(C)
D = event_counter(delayed_C, 1, 5, 11)
F = coincidence_delay(D, delay(E))
source_streams = [C, F, delayed_C, D]

source = np.load("/work/source_arrays.npz")
rate = int(source["rate"][0])
target_streams = []
for P, phase in source_streams:
    g = gcd(P, rate)
    assert phase % g == 0
    period = P // g
    target_phase = ((phase // g) * pow(rate // g, -1, period)) % period
    assert target_phase > 0
    target_streams.append((period, target_phase))

Wout = np.zeros((8, 8), dtype=np.float64)
bout = np.zeros(8, dtype=np.float64)
Vout = np.zeros((4, 8), dtype=np.float64)
hout = np.zeros(8, dtype=np.float64)
scales = [a["V"][0, 0], a["V"][1, 8],
          a["V"][2, 11], a["V"][3, 5]]
for j, ((period, phase), amplitude) in enumerate(zip(target_streams, scales)):
    x, p = 2*j, 2*j+1
    Wout[x, x] = Wout[p, x] = 1
    Wout[x, p] = Wout[p, p] = -period
    bout[x], bout[p] = 1, 3-period
    hout[x] = period-1-phase
    Vout[j, p] = amplitude

np.savez("/work/answer.npz", W=Wout, b=bout, V=Vout,
         c=source["c"].copy(), h0=hout)
np.save("/work/source_start.npy", source["h0"][None, :])
padded = np.zeros((1, 17), dtype=np.float64)
padded[0, :8] = hout
np.save("/work/target_start.npy", padded)

metadata = {
    "source_period_phase": source_streams,
    "target_period_phase": target_streams,
    "base_clocks": {"A": A, "B": B, "E": E},
    "coincidence_event": event
}
with open("/work/clock_derivation.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(json.dumps(metadata, indent=2))
print("Target h0:", hout)
print("Target b:", bout)
print("Saved /work/answer.npz")

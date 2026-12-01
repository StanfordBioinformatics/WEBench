# WHY: Derive exact periods using symbolic event delays and generalized-CRT compatibility, without computing any network trajectory.
import numpy as np
import sympy as sp
import json
import math
import itertools

q = lambda v: sp.Rational(float(v))
A, b, V = W["W"], W["b"], W["V"]
with open("/work/clock_parameters.json") as f:
    clocks = json.load(f)

# On the invariant clock cycle, r is binary and relu(P*r-x)=r.
# Store amplitudes and symbolic delayed-clock events, not activations.
amplitude = {}
events = {}
for name, p in clocks.items():
    ir = p["runit"]
    amplitude[ir] = sp.Rational(p["sr"])
    events[ir] = [(name, 0)]

detectors = {0: "E", 6: "A", 7: "D", 13: "F", 18: "C", 22: "B"}
for unit, name in detectors.items():
    p = clocks[name]
    ix, ir = p["xunit"], p["runit"]
    sx, sr, P = sp.Rational(p["sx"]), sp.Rational(p["sr"]), p["P"]
    k = -q(A[unit, ix]) * sx
    assert k > 0
    assert q(A[unit, ir]) * sr == k * P
    assert q(b[unit]) == 0
    assert set(np.flatnonzero(A[unit])) == {ix, ir}
    amplitude[unit] = k
    events[unit] = [(name, 1)]
    print("Detector", unit, "amplitude", k, "event", events[unit])

# Topological order of the feedforward coincidence gates.
for unit in [15, 9, 20, 1, 12]:
    sources = list(map(int, np.flatnonzero(A[unit])))
    k = -q(b[unit])
    assert len(sources) == 2 and k > 0
    assert all(src in events for src in sources)
    assert all(q(A[unit, src]) * amplitude[src] == k for src in sources)
    # k*relu(e1+e2-1) = k*(e1 AND e2) for binary events.
    amplitude[unit] = k
    events[unit] = [(name, delay + 1)
                    for src in sources for name, delay in events[src]]
    print("AND gate", unit, "amplitude", k, "events", events[unit])

covered = set(amplitude) | {p["xunit"] for p in clocks.values()}
assert covered == set(range(23))

periods = []
for j in range(4):
    units = list(map(int, np.flatnonzero(V[j])))
    assert len(units) == 1
    unit = units[0]
    assert q(V[j, unit]) * amplitude[unit] != 0
    congruences = []
    for name, delay in events[unit]:
        p = clocks[name]
        residue = (p["P"] - 1 - p["phase"] + delay) % p["P"]
        congruences.append((residue, p["P"]))
    conflicts = []
    for (a, m), (d, n) in itertools.combinations(congruences, 2):
        g = math.gcd(m, n)
        if (a - d) % g:
            conflicts.append((m, n, g, (a-d) % g))
    # Compatible congruences define exactly one residue class modulo the LCM.
    # Its nonzero event sequence has that minimal period.
    period = 1 if conflicts else math.lcm(*(m for _, m in congruences))
    periods.append(period)
    print("Output", j, "congruences", congruences,
          "conflicts", conflicts, "exact period", period)

digits = np.array([[float(d) for d in str(p).zfill(24)] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
assert np.all((digits >= 0) & (digits <= 9) & (digits == np.floor(digits)))
np.savez("/work/answer.npz", period_digits=digits)
print("Periods:", periods)
print("Digit rows:")
for p in periods:
    print(str(p).zfill(24))

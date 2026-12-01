# WHY: Synthesize the target from modular-clock and event-counter equations.
# This uses only weight-derived parameters, CRT, and initial-coordinate
# transformations; it neither executes a network nor fits behavior.
import json
import numpy as np
from sympy.ntheory.modular import solve_congruence

N = np.load("/work/normalized_source.npz")
names = N["names"].tolist()
idx = {name: i for i, name in enumerate(names)}
A, d, s, O = N["W"], N["b"], N["h0"], N["V"]

def integer(x):
    assert float(x).is_integer()
    return int(x)

period = {}
qinit = {}
for letter in "ABCD":
    qi, zi, ri = (idx[p + letter] for p in ("q","z","r"))
    p = -integer(A[qi,zi])
    expected_q = np.zeros(20)
    expected_q[qi], expected_q[zi] = 1, -p
    assert np.array_equal(A[qi], expected_q)
    assert np.array_equal(A[zi], expected_q)
    assert np.array_equal(A[ri], -expected_q)
    assert d[qi] == 1 and d[zi] == 3-p and d[ri] == 0
    assert s[zi] == s[ri] == 0
    period[letter] = p
    qinit[letter] = integer(s[qi])
    assert 0 < qinit[letter] < p-1

def intersect(*pairs):
    solution = solve_congruence(*pairs)
    assert solution is not None
    phase, p = map(int, solution)
    return phase, p

def delay(pattern):
    phase, p = pattern
    return (phase + 1) % p, p

def divide_events(pattern, counter):
    phase, p = pattern
    qi, zi = idx["q"+counter], idx["z"+counter]
    m = -integer(A[qi,zi])
    assert d[qi] == 0 and d[zi] == 1-m
    assert s[zi] == 0
    q0 = integer(s[qi])
    assert 0 <= q0 < m
    # An initial count q0 needs m-q0 input events, followed by the
    # counter's one-step response delay.
    lifted_phase = phase + 1 + (m-q0-1)*p
    # Exclude an initial-boundary transient for this instance.
    assert 0 < lifted_phase < m*p
    return lifted_phase, m*p

# I is the delayed coincidence of zB and rC.
I = delay(intersect(
    ((period["B"]-1-qinit["B"]) % period["B"], period["B"]),
    ((-qinit["C"]) % period["C"], period["C"])
))
E = divide_events(I, "E")

# K and J are delayed coincidences with rA and rD respectively.
K = delay(intersect(E, ((-qinit["A"]) % period["A"], period["A"])))
J = delay(intersect(E, ((-qinit["D"]) % period["D"], period["D"])))
F = divide_events(J, "F")

patterns = [F, K, J, E]  # Output order in V.
pulse_names = ["zF", "K", "J", "zE"]
rate = integer(W["rate"][0])
target_patterns = [
    ((a * pow(rate, -1, p)) % p, p) for a, p in patterns
]

TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th = np.zeros(8, dtype=np.float64)
for j, ((a,p), name) in enumerate(zip(target_patterns, pulse_names)):
    q, z = 2*j, 2*j+1
    TW[q,q] = TW[z,q] = 1
    TW[q,z] = TW[z,z] = -p
    Tb[q], Tb[z] = 1, 3-p
    Th[q], Th[z] = p-1-a, int(a == 0)
    TV[j,z] = O[j,idx[name]]
    assert np.count_nonzero(O[j]) == 1

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(N["c"], dtype=np.float64), h0=Th)
report = {
    "base_periods": period,
    "base_initial_coordinates": qinit,
    "source_patterns_phase_period": patterns,
    "target_patterns_phase_period": target_patterns,
    "target_initial_coordinates": Th.tolist()
}
with open("/work/design.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")

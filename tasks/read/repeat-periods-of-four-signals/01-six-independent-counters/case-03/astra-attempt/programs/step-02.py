# WHY: Verify the counter mechanism algebraically and compute event-period candidates using exact integer congruences, without evaluating a trajectory.
import numpy as np
from fractions import Fraction as F
from math import gcd, lcm
import json

Q = {name: np.vectorize(lambda x: F(float(x)))(np.asarray(a))
     for name, a in W.items()}
A, b, V, c, h = (Q[k] for k in ("W", "b", "V", "c", "h0"))

def row(i):
    return {j: A[i,j] for j in range(23) if A[i,j]}

spec = {
    "A": (12, 1, 3),
    "B": (4, 11, 9),
    "C": (7, 10, 2),
    "D": (6, 22, 18),
    "E": (8, 16, 20),
    "F": (14, 17, 19),
}
info = {}
for label, (x,z,r) in spec.items():
    a, M, k = b[x], -A[x,z], A[z,x]
    P, s, n0 = M*k, a*k, h[x]/a
    assert P.denominator == n0.denominator == 1
    P, n0 = int(P), int(n0)
    assert P >= 3 and 0 <= n0 <= P-2 and h[z] == 0
    assert row(x) == {x:F(1), z:-M}
    assert row(z) == {x:k, z:-k*M}
    assert b[z] == -s*(P-3)
    # These identities imply an invariant cycle:
    # x=a*n, z=s*1[n=P-1], 0<=n<P, with n advancing by 1 mod P.
    q = -A[r,x]
    assert q > 0 and row(r) == {x:-q, z:q*M} and b[r] == 0
    # On that cycle, r at time t>=1 is q*a*1[n(t)=0].
    info[label] = {
        "period":P, "initial_count":n0,
        "prewrap_residue":(P-1-n0)%P,
        "zero_residue":(-n0)%P,
        "prewrap_amplitude":str(s),
        "zero_amplitude":str(q*a),
    }
    print(label, "units", (x,z,r), info[label])

# Verify that each gate is a conjunction of equal-amplitude binary events:
# relu(K*e1 + K*e2 - K) = K*(e1 AND e2).
def gate(i, inputs, expected_amplitude):
    assert set(row(i)) == set(inputs)
    K = F(expected_amplitude)
    assert b[i] == -K
    for unit, amp in inputs.items():
        assert A[i,unit]*F(amp) == K

gate(15, {1:info["A"]["prewrap_amplitude"], 19:info["F"]["zero_amplitude"]}, F(1,8))
gate(21, {11:info["B"]["prewrap_amplitude"], 22:info["D"]["prewrap_amplitude"]}, F(1,8))
gate(0, {20:info["E"]["zero_amplitude"], 21:F(1,8)}, F(1,2))
gate(5, {3:info["A"]["zero_amplitude"], 16:info["E"]["prewrap_amplitude"]}, 4)
gate(13, {2:info["C"]["zero_amplitude"], 17:info["F"]["prewrap_amplitude"]}, 2)
for j, unit in enumerate((15,0,5,13)):
    assert [i for i in range(23) if V[j,i]] == [unit]
    assert V[j,unit] != 0

# All congruences in a group refer to the time entering the final gate.
# Gate 21 delays the B,D prewrap conjunction one step, hence its signal
# coincides with their zero events, aligned with the E zero detector.
groups = [
    [("A","prewrap_residue"), ("F","zero_residue")],
    [("B","zero_residue"), ("D","zero_residue"), ("E","zero_residue")],
    [("A","zero_residue"), ("E","prewrap_residue")],
    [("C","zero_residue"), ("F","prewrap_residue")],
]
periods = []
for j, group in enumerate(groups):
    congruences = [(info[name][kind], info[name]["period"]) for name,kind in group]
    checks = []
    for i, (r,p) in enumerate(congruences):
        for s,q in congruences[i+1:]:
            g = gcd(p,q)
            checks.append({"gcd":g, "difference_mod_gcd":(r-s)%g})
    feasible = all(x["difference_mod_gcd"] == 0 for x in checks)
    T = lcm(*(p for r,p in congruences)) if feasible else 1
    periods.append(T)
    print("output", j, "congruences", congruences,
          "compatibility", checks, "eventual period", T)

with open("/work/period_analysis.json", "w") as f:
    json.dump({"counters":info, "periods":periods}, f, indent=2)

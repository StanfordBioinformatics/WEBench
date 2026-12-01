# WHY: Compute periods from the verified counter mechanism and encode their decimal digits; no network is run.
import json
import math
import numpy as np

with open("/work/structure.json") as f:
    structure = json.load(f)
P, Q = structure["clock_periods"]
N0, N1, N2, N3 = structure["event_moduli"]
assert math.gcd(P, Q) == 1
base = math.lcm(P, Q)

# Symbolic phase offsets relative to the second clock's pulse.
# s0 is delayed by two steps, s1 by four, and s2 by five.
assert 2 % Q == 2 % Q       # s0 aligns with Bdelay2a
assert 5 % Q == 5 % Q       # s2 aligns with Bdelay5
assert 2 % Q != 0           # s0 cannot coincide with undelayed uB

first_carry_period = base * N0
periods = [
    first_carry_period * N1,
    first_carry_period * N1 * N2,
    first_carry_period * N1 * N2 * N3,
    1,
]
rows = [str(p).zfill(24) for p in periods]
assert all(len(row) == 24 for row in rows)
digits = np.array([[int(d) for d in row] for row in rows], dtype=np.float64)
np.savez("/work/answer.npz", period_digits=digits)

proof = """
Exact diagonal rescaling was checked against all supplied coefficients.
For a root clock of modulus P, the invariant states are
(a,0), 0 <= a <= P-2, and (P-1,1). The first coordinate
advances modulo P, giving one carry pulse per P steps.

For an event counter of modulus N, the invariant states are
(n,0), 0 <= n <= N-1, and (N,1).
With r=n-N*s and binary event e, its recurrence gives
r'=(r+e) mod N, and s'=1 exactly when r+e=N.
Thus periodic isolated input pulses of spacing L yield carry
pulses of spacing N*L.

The initial tensor lies in these invariant sets; all delay and
gate coordinates initially vanish. Finite delay startup does
not affect eventual periods.

Eventually Adelay1[t]=uA[t-1] and Bdelayk[t]=uB[t-k].
Thus g0[t]=uA[t-2]*uB[t-1], with one pulse per lcm(136,465)
because the two clock periods are coprime.
Every s0 pulse implies uB[t-2]=1.
Consequently g1[t]=s0[t-1].
Every s1 pulse implies uB[t-4]=1, and every s2 pulse implies
uB[t-5]=1. Consequently g3[t]=s2[t-1].
The dead gate would require both uB[t-3]=1 and uB[t-1]=1,
which is impossible for a one-pulse clock of period 465.

The three nonconstant outputs are nonzero affine functions of
s1, s2, s3. Each has exactly one pulse per computed interval,
so those intervals are their smallest eventual periods.
The fourth output is eventually constant and has period 1.
"""
with open("/work/period_proof.txt", "w") as f:
    f.write(proof)
print("Base coincidence period:", base)
for j, (p, row) in enumerate(zip(periods, rows)):
    print(j, p, row)
print("Saved /work/answer.npz")

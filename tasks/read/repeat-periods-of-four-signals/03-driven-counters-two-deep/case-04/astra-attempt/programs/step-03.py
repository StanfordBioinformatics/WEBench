# WHY: Derive periods by exact modular arithmetic on the identified counter
# parameters and initial offsets. No network states or trajectories are evaluated.
import math
import numpy as np
from sympy.ntheory.modular import solve_congruence

A = int(-W["W"][2, 2])
B = int(-W["W"][5, 5])
C = int(-W["W"][17, 17])
D = int(-W["W"][6, 6])
E = int(-W["W"][7, 7])
F = int(-W["W"][3, 3])

xA = int(2 * W["h0"][4])
xB = int(W["h0"][15] / 4)
xC = int(W["h0"][11])
xD = int(4 * W["h0"][8])

# Clock pulse phases: p at x=M-1, q at x=0.
pA, qA = (A - 1 - xA) % A, (-xA) % A
pB, qB = (B - 1 - xB) % B, (-xB) % B
pC, qC = (C - 1 - xC) % C, (-xC) % C

reverse_compatible = (pB - qA) % math.gcd(A, B) == 0
print("Reverse-gate residues modulo gcd:", pB % math.gcd(A,B),
      qA % math.gcd(A,B))
assert not reverse_compatible

coincidence_phase, AB_period = map(int, solve_congruence((pA, A), (qB, B)))
a_phase = (coincidence_phase + 1) % AB_period
assert 0 < a_phase < AB_period and 0 <= xD < D

# One gate delay, then one counter delay. D-xD input events reach the
# first counter wrap; subsequent wraps are D input periods apart.
D_period = D * AB_period
D_phase = (a_phase + 1 + (D - xD - 1) * AB_period) % D_period

g = math.gcd(D_period, C)
same_compatible = (D_phase - pC) % g == 0
opposite_compatible = (D_phase - qC) % g == 0
print("D/C gcd and residues:", g, D_phase % g, pC % g, qC % g)
assert same_compatible and not opposite_compatible

e_period = math.lcm(D_period, C)
periods = [E * e_period, 1, F * E * e_period, 1]
print("AB pulse period:", AB_period)
print("D pulse period:", D_period)
print("e pulse period:", e_period)
print("Exact output periods:", periods)

# A single-residue pulse train has no smaller eventual period.
# Each downstream counter retains every E-th or F-th pulse respectively.
digits = np.array([[int(ch) for ch in str(p).zfill(24)] for p in periods],
                  dtype=np.float64)
assert digits.shape == (4, 24)
assert np.all((digits >= 0) & (digits <= 9))
np.savez("/work/answer.npz", period_digits=digits)
for row in digits:
    print("".join(str(int(d)) for d in row))

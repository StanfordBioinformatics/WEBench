# WHY: Construct an eight-unit network by symbolic clock/counter reduction.
# This transforms weights and initial-phase parameters; it does not run a network.
import numpy as np
from sympy.ntheory.modular import crt

S = W
A, b, V, c, h = (np.asarray(S[k]) for k in ("W", "b", "V", "c", "h0"))

# Normalized source clock periods and initial phases.
PA = int(-A[0, 2] / 64)       # 7
PB = int(-A[12, 5] / 2)      # 9
PC = int(-A[15, 11] / 16)    # 8
a0 = int(h[0] / b[0])
b0 = int(h[12] / b[12])
c0 = int(h[15] / b[15])

# h8/2 is the coincidence of C's reset and B's terminal pulse,
# delayed by one step. Solve its phase congruences.
phase_z, period_z = map(int, crt(
    [PC, PB],
    [(1 - c0) % PC, (PB - b0) % PB]
))

# The source's next counter has normalized state 2*h9 and modulus 5.
ND = int(-A[9, 10] / 8)
d0 = int(2 * h[9])
phase_d = phase_z + 1 + (ND - d0 - 1) * period_z
period_d = ND * period_z

# Coincidence with A's reset selects one D event out of seven.
# k is the zero-based index of the selected D event.
k = ((-a0 - phase_d) * pow(period_d, -1, PA)) % PA
f0 = PA - (k + 1)
NE = int(-A[13, 7])

T = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)

# Autonomous period-P pulse: q'=[q+1-P*p]+, p'=[q+1-P*p-(P-2)]+.
T[0, 0], T[0, 1], tb[0] = 1, -period_z, 1
T[1] = T[0]
tb[1] = 3 - period_z

# Event divider: q'=[q+input-N*p]+, p'=[q+input-N*p-(N-1)]+.
for q, p, incoming, modulus in [(2, 3, 1, ND), (4, 5, 3, PA), (6, 7, 5, NE)]:
    T[q, q], T[q, incoming], T[q, p] = 1, 1, -modulus
    T[p] = T[q]
    tb[p] = -(modulus - 1)

TV = np.zeros((4, 8), dtype=np.float64)
TV[0, 1] = V[0, 8] * 2
TV[1, 3] = V[1, 10] / 16
TV[2, 5] = V[2, 14] * 32
TV[3, 7] = V[3, 7] / 4
th = np.array([period_z - 1 - phase_z, 0, d0, 0, f0, 0, 4*h[13], 4*h[7]],
              dtype=np.float64)

np.savez("/work/answer.npz", W=T, b=tb, V=TV, c=c.copy(), h0=th)
np.savez("/work/source_copy.npz", **{key: np.array(S[key]) for key in S})
print("Clock periods:", PA, PB, PC)
print("Combined clock phase/period:", phase_z, period_z)
print("Divider moduli:", ND, PA, NE)
print("Third-stage initial count:", f0)
print("Target W:\n", T, "\nb:", tb, "\nV:\n", TV, "\nc:", c, "\nh0:", th)

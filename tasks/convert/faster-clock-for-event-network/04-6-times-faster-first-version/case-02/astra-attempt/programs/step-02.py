# WHY: Write an analytic modular-clock construction derived from the source weights, without running either network.
import numpy as np
from sympy.ntheory.modular import crt

# Symbolic event-phase arithmetic from the normalized source clocks.
phase_ab = (int(crt([7, 11], [-2, -4])[0]) + 1) % 77
phase_count7 = (phase_ab + 1 + 3 * 77) % 539
phase_joint = (int(crt([539, 13], [phase_count7, 4])[0]) + 1) % 7007
phase_final = (phase_joint + 1 + 3 * 7007) % (6 * 7007)
assert phase_final % 6 != 0

periods = [77, 7007, 7007]
source_phases = [phase_ab, (phase_joint + 1) % 7007, phase_joint]
phases = [(a * pow(6, -1, p)) % p for a, p in zip(source_phases, periods)]

A = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
V = np.zeros((4, 6), dtype=np.float64)
c = np.array([3, -1, 2, 3], dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)

# Invariant: q is an integer in [0,P-1], p=max(q-(P-2),0).
# The transition advances q modulo P, and p marks its last residue.
for i, (period, phase, amplitude) in enumerate(zip(periods, phases, [5, 2, 1])):
    q, pulse = 2*i, 2*i+1
    A[q, q] = A[pulse, q] = 1
    A[q, pulse] = A[pulse, pulse] = -period
    b[q], b[pulse] = 1, 3-period
    h0[q] = (period-1-phase) % period
    h0[pulse] = max(h0[q]-(period-2), 0)
    V[i, pulse] = amplitude

np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h0)
print("Periods:", periods)
print("Target phase parameters:", phases)
print("Saved /work/answer.npz")

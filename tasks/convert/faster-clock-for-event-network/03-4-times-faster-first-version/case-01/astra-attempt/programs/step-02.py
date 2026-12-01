# WHY: Algebraically normalize the source mechanism and compile its event periods
# and phases into four independent two-unit counters. No trajectory is evaluated.
import numpy as np
from sympy.ntheory.modular import crt

S = W
idx = np.array([15, 4, 16, 18, 3, 9, 14, 5, 17, 1, 10, 0])
scale = np.array([16, 1/8, 1/32, 8, 16, 4, 1/4, 1/16, 32, 8, 1/4, 1/2])
names = ["a", "u", "b", "v", "d", "e", "z", "f", "p", "w", "g", "l"]

A = scale[:, None] * S["W"][np.ix_(idx, idx)] / scale[None, :]
B = scale * S["b"][idx]
I = scale * S["h0"][idx]
O = S["V"][:, idx] / scale[None, :]
other = np.setdiff1d(np.arange(20), idx)
assert np.all(S["W"][np.ix_(idx, other)] == 0)
assert np.all(S["V"][:, other] == 0)

expected_A = np.zeros((12, 12))
expected_B = np.zeros(12)
for row, terms, bias in [
    (0, {0:1, 1:-7}, 1),
    (1, {0:1, 1:-7}, -4),
    (2, {2:1, 3:-9}, 1),
    (3, {2:1, 3:-9}, -6),
    (4, {2:-1, 3:9}, 0),
    (5, {4:1, 1:1}, -1),
    (6, {6:1, 7:-5, 5:1}, 0),
    (7, {6:1, 7:-5, 5:1}, -4),
    (8, {7:1}, 0),
    (9, {9:1, 10:-7, 8:1}, 0),
    (10, {9:1, 10:-7, 8:1}, -6),
    (11, {10:1}, 0),
]:
    for col, value in terms.items():
        expected_A[row, col] = value
    expected_B[row] = bias
assert np.array_equal(A, expected_A)
assert np.array_equal(B, expected_B)
assert np.array_equal(I, [1,0,1,0,0,0,0,0,0,3,0,0])
expected_O = np.zeros((4, 12))
expected_O[0, 8] = 5
expected_O[1, 5] = 3
expected_O[2, 11] = 2
expected_O[3, 10] = 4
assert np.array_equal(O, expected_O)

# Clock invariants: u = [a == Pa-1], v = [b == Pb-1],
# d = [b == 0]. Thus the delayed coincidence e has clock
# residues a=0 and b=1.
Pa, Pb = int(-A[0, 1]), int(-A[2, 3])
phi_e, period_e = map(int, crt(
    [Pa, Pb], [(-int(I[0])) % Pa, (1-int(I[2])) % Pb]
))

# A modulo-m event accumulator wraps after m-initial_count arrivals.
# Its wrap pulse has one step of latency; p has a further one-step delay.
m1, m2 = int(-A[6, 7]), int(-A[9, 10])
period_p = m1 * period_e
phi_p = phi_e + (m1 - int(I[6]) - 1) * period_e + 2
period_g = m2 * period_p
phi_g = phi_p + (m2 - int(I[9]) - 1) * period_p + 1

periods = [period_p, period_e, period_g, period_g]
source_phases = [phi_p, phi_e, phi_g + 1, phi_g]
rate = int(S["rate"][0])
phases = [(phi * pow(rate, -1, period)) % period
          for phi, period in zip(source_phases, periods)]
assert all(0 <= phi < period for phi, period in zip(source_phases, periods))

# For P >= 3, this pair preserves x in {0,...,P-1},
# q=[x==P-1], and increments x modulo P:
# x' = relu(x-P*q+1), q' = relu(x-P*q+3-P).
TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th = np.zeros(8, dtype=np.float64)
amplitudes = [O[0,8], O[1,5], O[2,11], O[3,10]]
for j, (period, phase, amplitude) in enumerate(zip(periods, phases, amplitudes)):
    x, q = 2*j, 2*j+1
    TW[x, x] = TW[q, x] = 1
    TW[x, q] = TW[q, q] = -period
    Tb[x], Tb[q] = 1, 3-period
    Th[x], Th[q] = period-1-phase, int(phase == 0)
    TV[j, q] = amplitude

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th)
np.save("/work/source_start.npy", S["h0"][None, :])
np.save("/work/target_start.npy", np.pad(Th, (0, 12))[None, :])
np.savez("/work/mechanism.npz", A=A, b=B, initial=I, V=O,
         periods=np.array(periods), source_phases=np.array(source_phases),
         target_phases=np.array(phases))
print("Normalized initial parameters:", dict(zip(names, I)))
print("Periods:", periods)
print("Source event phases:", source_phases)
print("Re-clocked event phases:", phases)
print("Target h0:", Th)
print("Wrote /work/answer.npz")

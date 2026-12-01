# WHY: Derive pulse periods/phases from the normalized symbolic mechanisms
# using congruence algebra, then write an exact integer-weight design.
# No recurrent states or output trajectories are evaluated.
import numpy as np
from sympy.ntheory.modular import solve_congruence

S = np.load("/work/normalized_source.npz")
M, z0 = S["W"], S["h0"]

def clock(x_index, p_index):
    period = int(-M[x_index, p_index])
    initial_count = int(z0[x_index])
    assert z0[p_index] == 0
    assert 0 <= initial_count <= period - 2
    return (period - 1 - initial_count, period)

def delayed_coincidence(a, b):
    result = solve_congruence(a, b)
    assert result is not None
    residue, period = map(int, result)
    # This instance needs no wraparound or initial delayed pulse.
    assert residue + 1 < period
    return (residue + 1, period)

def delay(a):
    residue, period = a
    assert residue + 1 < period
    return (residue + 1, period)

def event_counter(drive, count_index, pulse_index):
    residue, period = drive
    modulus = int(-M[count_index, pulse_index])
    initial_count = int(z0[count_index])
    assert z0[pulse_index] == 0
    assert 0 <= initial_count < modulus
    first = residue + 1 + (modulus - initial_count - 1) * period
    assert 0 < first < modulus * period
    return (first, modulus * period)

p10 = clock(6, 3)
p12 = clock(8, 10)
p8  = clock(1, 16)
p7  = clock(13, 9)
A = delayed_coincidence(p10, p12)
a_pulse = event_counter(A, 0, 19)
B = delayed_coincidence(delay(p8), a_pulse)
C = delayed_coincidence(p7, B)
e_pulse = event_counter(B, 2, 15)
F = delayed_coincidence(e_pulse, delay(p7))

schedules = [C, a_pulse, F, e_pulse]
amplitudes = [3, 2, 4, 3]
TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th = np.zeros(8, dtype=np.float64)

# Invariant: x in {0,...,P-1}, p = relu(x-(P-2)).
# Update: (x',p') = (relu(x-P*p+1), relu(x-P*p+3-P)).
# Thus x advances modulo P and p marks its last residue.
for j, ((phase, period), amplitude) in enumerate(zip(schedules, amplitudes)):
    x, p = 2*j, 2*j+1
    TW[x, x] = TW[p, x] = 1
    TW[x, p] = TW[p, p] = -period
    Tb[x], Tb[p] = 1, 3-period
    Th[x] = period - 1 - phase
    TV[j, p] = amplitude
    print(f"Output {j}: period={period}, phase={phase}, amplitude={amplitude}")

target = dict(W=TW, b=Tb, V=TV, c=S["c"].copy(), h0=Th)
assert all(a.dtype == np.float64 for a in target.values())
assert all(np.max(np.abs(a)) <= 1e12 for a in target.values())
np.savez("/work/answer.npz", **target)

start = np.zeros((1, 21), dtype=np.float64)
start[0, :8] = Th
np.save("/work/target_start.npy", start)
print("Target h0:", Th)
print("Wrote /work/answer.npz")

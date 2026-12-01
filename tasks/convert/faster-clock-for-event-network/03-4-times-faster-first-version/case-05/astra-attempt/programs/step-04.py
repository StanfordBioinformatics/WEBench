# WHY: Verify a symbolic clock/counter normalization, solve its event congruences,
# and write the resulting analytic six-unit design. No network is executed.
import numpy as np
from math import gcd
from sympy.ntheory.modular import solve_congruence

src = np.load("/work/source_arrays.npz")
s = np.array([
    1/16, 1/8, 1/16, 8, 1/2, 1/16, 1/8, 1, 16, 4,
    8, 1/8, 1/16, 1/4, 2, 1/16, 16, 16, 4, 1/8
], dtype=np.float64)
A = s[:, None] * src["W"] / s[None, :]
b = s * src["b"]
v = src["V"] / s[None, :]
initial = s * src["h0"]

# Normalized names:
# clocks (x, peak, reset): A=(7,15,1), B=(9,13,3),
# C=(11,5,6), D=(12,19,18).
# events: E0=17, R=8, E1=14, S=16, E2=4.
expected_A = np.zeros_like(A)
expected_b = np.zeros_like(b)
def row(i, terms, bias=0):
    for j, value in terms.items():
        expected_A[i,j] = value
    expected_b[i] = bias

clocks = [(7,15,1,12), (9,13,3,10), (11,5,6,9), (12,19,18,11)]
for x, peak, reset, P in clocks:
    row(x, {x:1, peak:-P}, 1)
    row(peak, {x:1, peak:-P}, 3-P)
    row(reset, {x:-1, peak:P})
    assert 0 < initial[x] < P-1
    assert initial[peak] == initial[reset] == 0

row(17, {3:1, 18:1}, -1)
row(2, {2:1, 8:-5, 17:1})
row(8, {2:1, 8:-5, 17:1}, -4)
row(14, {6:1, 8:1}, -1)
row(0, {0:1, 16:-7, 14:1})
row(16, {0:1, 16:-7, 14:1}, -6)
row(4, {15:1, 16:1}, -1)
row(10, {3:1, 8:1}, -1)
assert np.array_equal(A, expected_A)
assert np.array_equal(b, expected_b)

expected_v = np.zeros_like(v)
expected_v[0,17] = 3
expected_v[1,4] = 1
expected_v[2,14] = 5
expected_v[3,16] = 2
assert np.array_equal(v, expected_v)
assert np.all(initial[[17,8,14,16,4,10]] == 0)

def meet(*congruences):
    result = solve_congruence(*[(int(a), int(p)) for a,p in congruences])
    assert result is not None
    return tuple(map(int, result))

def counter_event(event, modulus, initial_count):
    phase, period = event
    # Each modulus-th incoming event produces the counter pulse one step later.
    return (phase + (modulus-int(initial_count)-1)*period + 1,
            modulus*period)

E0 = meet((1-initial[9], 10), (1-initial[12], 11))
R = counter_event(E0, 5, initial[2])
E1 = meet((1-initial[11], 9), (R[0]+1, R[1]))
S = counter_event(E1, 7, initial[0])
E2 = meet((12-initial[7], 12), (S[0]+1, S[1]))
assert E1[0] >= R[0]+1 and E2[0] >= S[0]+1

rate = int(src["rate"][0])
def reclock(event):
    phase, period = event
    d = gcd(rate, period)
    if phase % d:
        return None
    new_period = period // d
    new_phase = ((phase // d) * pow(rate // d, -1, new_period)) % new_period
    return new_phase, new_period

events = [E0, E2, E1, S]
sampled = [reclock(e) for e in events]
assert sampled[3] is None

target_W = np.zeros((6,6), dtype=np.float64)
target_b = np.zeros(6, dtype=np.float64)
target_V = np.zeros((4,6), dtype=np.float64)
target_c = src["c"].copy()
target_h0 = np.zeros(6, dtype=np.float64)

for j, amplitude in enumerate([3,1,5]):
    phase, P = sampled[j]
    x, peak = 2*j, 2*j+1
    # Invariant: x is a residue modulo P, peak=1 iff x=P-1.
    target_W[x,x] = target_W[peak,x] = 1
    target_W[x,peak] = target_W[peak,peak] = -P
    target_b[x], target_b[peak] = 1, 3-P
    target_h0[x] = (P-1-phase) % P
    target_h0[peak] = int(phase == 0)
    target_V[j,peak] = amplitude

np.savez("/work/answer.npz", W=target_W, b=target_b, V=target_V,
         c=target_c, h0=target_h0)
np.save("/work/source_initial.npy", src["h0"][None,:])
padded = np.zeros((1,20), dtype=np.float64)
padded[0,:6] = target_h0
np.save("/work/target_initial.npy", padded)
print("Normalized weight identities: exact.")
print("Source event (phase, period), in output order:", events)
print("Reclocked event (phase, period):", sampled)
print("Target W:\n", target_W)
print("Target b:", target_b)
print("Target V:\n", target_V)
print("Target c:", target_c)
print("Target h0:", target_h0)

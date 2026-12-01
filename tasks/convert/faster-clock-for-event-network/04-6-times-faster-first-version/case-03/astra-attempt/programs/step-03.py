# WHY: Compile the source's clock/counter mechanism into four independent
# two-unit clocks using weight normalization and integer congruences only.
# This block does not step either network or compute a trajectory.
import numpy as np
from math import gcd
from sympy.ntheory.modular import crt

s = np.load("/work/source_weights.npz")
names = ["q7", "e7", "q11", "e11", "r11", "q13", "e13",
         "A", "q5", "e5", "B", "q8", "e8"]
idx = np.array([6, 3, 14, 16, 0, 7, 11, 13, 10, 8, 12, 5, 17])
scale = np.array([16, 16, .5, .125, .25, 1/32, 32,
                  16, 1, 1/16, 32, 1/8, 1/16], dtype=np.float64)
M = s["W"][np.ix_(idx, idx)] * scale[None, :] / scale[:, None]
d = s["b"][idx] / scale
z0 = s["h0"][idx] / scale
O = s["V"][:, idx] * scale[None, :]
unused = np.setdiff1d(np.arange(18), idx)
assert np.all(s["W"][np.ix_(idx, unused)] == 0)
assert np.all(s["V"][:, unused] == 0)

# Verify the normalized mechanism directly against the weight tensors.
E = np.zeros_like(M)
f = np.zeros_like(d)
lookup = {n: i for i, n in enumerate(names)}
def row(name, bias, **coeff):
    i = lookup[name]
    f[i] = bias
    for n, value in coeff.items():
        E[i, lookup[n]] = value

row("q7", 1, q7=1, e7=-7)
row("e7", -4, q7=1, e7=-7)
row("q11", 1, q11=1, e11=-11)
row("e11", -8, q11=1, e11=-11)
row("r11", 0, q11=-1, e11=11)
row("q13", 1, q13=1, e13=-13)
row("e13", -10, q13=1, e13=-13)
row("A", -1, r11=1, e7=1)
row("q5", 0, q5=1, A=1, e5=-5)
row("e5", -4, q5=1, A=1, e5=-5)
row("B", -1, e5=1, e13=1)
row("q8", 0, q8=1, B=1, e8=-8)
row("e8", -7, q8=1, B=1, e8=-8)
assert np.array_equal(M, E)
assert np.array_equal(d, f)
assert np.array_equal(z0, [1,0,7,0,0,7,0,0,2,0,0,3,0])
expected_O = np.zeros_like(O)
for j, name, gain in [(0, "A", 5), (1, "B", 3),
                      (2, "e8", 3), (3, "e5", 5)]:
    expected_O[j, lookup[name]] = gain
assert np.array_equal(O, expected_O)

# Clock invariant: q is a residue modulo P and e indicates q=P-1.
# Coincidence gates add one delay; event counters overflow after M-q0 events.
def combine(periods, phases):
    phase, period = crt(periods, phases)
    return int(period), int(phase)

q7, q11, q13 = (int(z0[lookup[n]]) for n in ("q7", "q11", "q13"))
PA, aA = combine([7, 11], [(-q7) % 7, (1-q11) % 11])
PD, aD = 5*PA, aA + 1 + (5-int(z0[lookup["q5"]])-1)*PA
PB, aB = combine([PD, 13], [(aD+1) % PD, (-q13) % 13])
PC, aC = 8*PB, aB + 1 + (8-int(z0[lookup["q8"]])-1)*PB
source_periods = [PA, PB, PC, PD]
source_phases = [aA, aB, aC, aD]
assert all(0 < a < p for p, a in zip(source_periods, source_phases))

rate = int(s["rate"][0])
periods, phases = [], []
for P, a in zip(source_periods, source_phases):
    g = gcd(P, rate)
    assert a % g == 0
    p = P // g
    phase = ((a // g) * pow(rate // g, -1, p)) % p
    periods.append(p)
    phases.append(phase)

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, (p, phase, gain) in enumerate(zip(periods, phases, [5,3,3,5])):
    q, e = 2*j, 2*j+1
    TW[q, q] = TW[e, q] = 1
    TW[q, e] = TW[e, e] = -p
    Tb[q], Tb[e] = 1, 3-p
    Th0[q] = p-1-phase
    Th0[e] = int(phase == 0)
    TV[j, e] = gain

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=s["c"].copy(), h0=Th0)
np.save("/work/source_input.npy", s["h0"][None, :])
target_input = np.zeros((1, 18), dtype=np.float64)
target_input[0, :8] = Th0
np.save("/work/target_input.npy", target_input)

print("Normalized mechanism verified against source weights.")
print("Source (period, phase), output order:", list(zip(source_periods, source_phases)))
print("Target (period, phase), output order:", list(zip(periods, phases)))
print("Target initial state:", Th0)
print("Saved /work/answer.npz")

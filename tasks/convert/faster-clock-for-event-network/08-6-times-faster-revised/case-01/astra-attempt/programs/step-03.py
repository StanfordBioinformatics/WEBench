# WHY: Build an analytic clock transformation from weight identities and modular
# arithmetic. This neither runs a network nor fits to behavioral examples.
import numpy as np
from math import gcd
from sympy.ntheory.modular import crt

src = W
names = ["A", "a", "D", "d", "C", "c", "Cwrap", "E",
         "N", "n", "Awrap", "F", "f", "G"]
idx = np.array([4, 13, 17, 1, 16, 2, 12, 8, 0, 9, 5, 7, 10, 18])
scale = np.array([.5, .25, 8, 1, 8, 8, 1/32, 32,
                  4, 4, 8, 1/32, 1/8, 1/16], dtype=np.float64)
pos = {name: i for i, name in enumerate(names)}
other = np.setdiff1d(np.arange(19), idx)
assert np.all(src["W"][np.ix_(idx, other)] == 0)
assert np.all(src["V"][:, other] == 0)

cw = scale[:, None] * src["W"][np.ix_(idx, idx)] / scale[None, :]
cb = scale * src["b"][idx]
cv = src["V"][:, idx] / scale[None, :]
ch0 = scale * src["h0"][idx]  # Coordinate change of the supplied initial tensor.

# Verify the exact canonical mechanism against the supplied weights.
rules = {
    "A":     ({"A": 1, "a": -9}, 1),
    "a":     ({"A": 1, "a": -9}, -6),
    "D":     ({"D": 1, "d": -7}, 1),
    "d":     ({"D": 1, "d": -7}, -4),
    "C":     ({"C": 1, "c": -11}, 1),
    "c":     ({"C": 1, "c": -11}, -8),
    "Cwrap": ({"C": -1, "c": 11}, 0),
    "E":     ({"d": 1, "Cwrap": 1}, -1),
    "N":     ({"N": 1, "E": 1, "n": -7}, 0),
    "n":     ({"N": 1, "E": 1, "n": -7}, -6),
    "Awrap": ({"A": -1, "a": 9}, 0),
    "F":     ({"F": 1, "n": 1, "f": -5}, 0),
    "f":     ({"F": 1, "n": 1, "f": -5}, -4),
    "G":     ({"Awrap": 1, "n": 1}, -1),
}
expected_w = np.zeros_like(cw)
expected_b = np.zeros_like(cb)
for name, (incoming, bias) in rules.items():
    for parent, weight in incoming.items():
        expected_w[pos[name], pos[parent]] = weight
    expected_b[pos[name]] = bias
assert np.array_equal(cw, expected_w)
assert np.array_equal(cb, expected_b)
assert np.array_equal(ch0, [4, 0, 2, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0])

expected_v = np.zeros_like(cv)
for j, name, amplitude in [(0, "f", 2), (1, "G", 4),
                           (2, "E", 5), (3, "n", 1)]:
    expected_v[j, pos[name]] = amplitude
assert np.array_equal(cv, expected_v)

# For an autonomous clock:
# x' = relu(x + 1 - P*p), p' = relu(x + 3 - P - P*p).
# The invariant is x in {0,...,P-1}, p = 1 iff x=P-1.
PA = int(-cw[pos["A"], pos["a"]])
PD = int(-cw[pos["D"], pos["d"]])
PC = int(-cw[pos["C"], pos["c"]])
a_wrap = (-int(ch0[pos["A"]])) % PA
d_top = (PD - 1 - int(ch0[pos["D"]])) % PD
c_wrap = (-int(ch0[pos["C"]])) % PC

# Coincidence gates introduce one step of delay.
coincidence, PE = map(int, crt([PD, PC], [d_top, c_wrap]))
aE = (coincidence + 1) % PE
assert 1 <= aE < PE - 1

# A zero-initialized M-event counter, driven by a period-P pulse with
# first phase a, has pulse period M*P and phase a+(M-1)*P+1.
MN = int(-cw[pos["N"], pos["n"]])
PN = MN * PE
aN = aE + (MN - 1) * PE + 1
assert 0 < aN < PN - 1

MF = int(-cw[pos["F"], pos["f"]])
PF = MF * PN
aF = aN + (MF - 1) * PN + 1
assert 0 < aF < PF

coincidence_G, PG = map(int, crt([PA, PN], [a_wrap, aN]))
aG = (coincidence_G + 1) % PG
assert aG != 0

source_period = [PF, PG, PE, PN]
source_phase = [aF, aG, aE, aN]
amplitude = [int(cv[j, pos[name]]) for j, name in
             enumerate(["f", "G", "E", "n"])]

rate = int(src["rate"][0])
period, phase = [], []
for P, a in zip(source_period, source_phase):
    g = gcd(rate, P)
    assert a % g == 0
    Q = P // g
    z = ((a // g) * pow(rate // g, -1, Q)) % Q
    period.append(Q)
    phase.append(z)

tw = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4, 8), dtype=np.float64)
th0 = np.zeros(8, dtype=np.float64)
for j, (P, a, amp) in enumerate(zip(period, phase, amplitude)):
    x, p = 2*j, 2*j+1
    tw[x, x], tw[x, p] = 1, -P
    tw[p, x], tw[p, p] = 1, -P
    tb[x], tb[p] = 1, 3-P
    th0[x] = (P - 1 - a) % P
    th0[p] = int(a == 0)
    tv[j, p] = amp

np.savez("/work/answer.npz", W=tw, b=tb, V=tv,
         c=np.array(src["c"], dtype=np.float64), h0=th0)
np.save("/work/source_initial.npy", np.asarray(src["h0"])[None, :])
target_input = np.zeros((1, 19), dtype=np.float64)
target_input[0, :8] = th0
np.save("/work/target_initial.npy", target_input)
np.savez("/work/clock_parameters.npz",
         source_period=source_period, source_phase=source_phase,
         target_period=period, target_phase=phase, amplitude=amplitude)

print("Canonical weight identities: exact.")
print("Source periods:", source_period)
print("Source phases:", source_phase)
print("Target periods:", period)
print("Target phases:", phase)
print("Target h0:", th0)
print("Saved /work/answer.npz")

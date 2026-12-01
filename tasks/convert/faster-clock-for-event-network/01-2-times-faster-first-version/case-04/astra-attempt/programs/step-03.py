# WHY: Verify the source's normalized mechanism from weights, combine event
# periods/phases algebraically, and write four independent reclocked pulse clocks.
# This block does not evaluate any network recurrence.
import numpy as np
import json
from sympy.ntheory.modular import solve_congruence

names = ["A", "a", "az", "B", "f", "C", "g",
         "q", "d", "e", "echo", "j", "z", "l", "p"]
idx = np.array([10, 0, 14, 17, 6, 16, 12, 4, 1, 7, 8, 3, 13, 5, 11])
sc = np.array([1/32, 1, 1/2, 1/2, 1, 8, 8,
               1, 1/32, 1/8, 1, 16, 1, 1/4, 16], dtype=np.float64)
pos = {n: i for i, n in enumerate(names)}
N = sc[:, None] * W["W"][np.ix_(idx, idx)] / sc[None, :]
nb = sc * W["b"][idx]
init = sc * W["h0"][idx]
NV = W["V"][:, idx] / sc[None, :]

expected = {
    "A": ({"A": 1, "a": -6}, 1),
    "a": ({"A": 1, "a": -6}, -3),
    "az": ({"A": -1, "a": 6}, 0),
    "B": ({"B": 1, "f": -11}, 1),
    "f": ({"B": 1, "f": -11}, -8),
    "C": ({"C": 1, "g": -14}, 1),
    "g": ({"C": 1, "g": -14}, -11),
    "q": ({"f": 1, "g": 1}, -1),
    "d": ({"d": 1, "q": 1, "e": -8}, 0),
    "e": ({"d": 1, "q": 1, "e": -8}, -7),
    "echo": ({"q": 1}, 0),
    "j": ({"e": 1}, 0),
    "z": ({"j": 1, "az": 1}, -1),
    "l": ({"l": 1, "j": 1, "p": -7}, 0),
    "p": ({"l": 1, "j": 1, "p": -7}, -6),
}
for n, (coeffs, bias) in expected.items():
    row = np.zeros(len(names))
    for src, value in coeffs.items():
        row[pos[src]] = value
    assert np.array_equal(N[pos[n]], row)
    assert nb[pos[n]] == bias

unused = sorted(set(range(18)) - set(idx))
assert np.all(W["W"][np.ix_(idx, unused)] == 0)
assert np.all(W["V"][:, unused] == 0)
readout = np.zeros_like(NV)
for out, n, amp in [(0, "e", 5), (1, "echo", 4), (2, "z", 5), (3, "p", 4)]:
    readout[out, pos[n]] = amp
assert np.array_equal(NV, readout)

initial = dict(zip(names, map(int, init)))
assert np.array_equal(init, np.array([initial[n] for n in names]))
assert all(initial[n] == 0 for n in names if n not in ("A", "B", "C", "d"))

PA = int(-N[pos["A"], pos["a"]])
PB = int(-N[pos["B"], pos["f"]])
PC = int(-N[pos["C"], pos["g"]])
M = int(-N[pos["d"], pos["e"]])
L = int(-N[pos["l"], pos["p"]])
rate = int(W["rate"][0])

# A clock pair satisfies x' = relu(x+1-P*s),
# s' = relu(x+3-P-P*s). On its integer invariant orbit,
# x is modulo P and s marks x=P-1.
# f and g coincide at this CRT phase; q delays their conjunction once.
root_phase, qperiod = map(int, solve_congruence(
    ((PB - 1 - initial["B"]) % PB, PB),
    ((PC - 1 - initial["C"]) % PC, PC)))
qphase = root_phase + 1

# Counter d emits on its (M-d_initial)-th q event.
dperiod = M * qperiod
dphase = qphase + 1 + (M - initial["d"] - 1) * qperiod

# z intersects the twice-delayed d emission with the delayed A-zero phase.
zphase, zperiod = map(int, solve_congruence(
    ((dphase + 2) % dperiod, dperiod),
    ((1 - initial["A"]) % PA, PA)))

# Counter l receives the once-delayed d emission.
pperiod = L * dperiod
pphase = dphase + 2 + (L - initial["l"] - 1) * dperiod

source_periods = [dperiod, qperiod, zperiod, pperiod]
source_phases = [dphase, qphase + 1, zphase, pphase]
assert all(p % rate == 0 for p in source_periods + source_phases)
periods = [p // rate for p in source_periods]
phases = [p // rate for p in source_phases]

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for out, (period, phase, amp) in enumerate(zip(periods, phases, [5, 4, 5, 4])):
    assert 0 < phase < period
    x, s = 2*out, 2*out + 1
    TW[x, x] = TW[s, x] = 1
    TW[x, s] = TW[s, s] = -period
    Tb[x], Tb[s] = 1, 3 - period
    Th0[x] = period - 1 - phase
    TV[out, s] = amp

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(W["c"], dtype=np.float64, copy=True), h0=Th0)
np.save("/work/source_start.npy", np.array(W["h0"], copy=True)[None, :])
target_start = np.zeros((1, 18), dtype=np.float64)
target_start[0, :8] = Th0
np.save("/work/target_start.npy", target_start)

details = dict(normalized_initial=initial,
               source_periods=source_periods, source_phases=source_phases,
               target_periods=periods, target_phases=phases)
with open("/work/design.json", "w") as f:
    json.dump(details, f, indent=2)
print(json.dumps(details, indent=2))
print("Target h0:", Th0)
print("Saved /work/answer.npz; no network execution performed.")

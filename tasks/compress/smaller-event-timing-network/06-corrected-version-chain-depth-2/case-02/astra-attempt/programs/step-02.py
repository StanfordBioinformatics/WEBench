# WHY: Verify normalized weight equations, solve their event congruences,
# and construct four independent two-unit clocks. No network is run here.
import numpy as np
import json
from sympy.ntheory.modular import solve_congruence

src = W
A, b, V, c, h = [src[k] for k in ("W", "b", "V", "c", "h0")]

# z_name = scale * source_hidden[index].
coords = {
    "As": (3, 0.5), "Ap": (0, 32.0),
    "Cs": (2, 1.0), "Cp": (15, 32.0),
    "Ds": (14, 1/32), "Dp": (11, 0.5),
    "Dd": (4, 32.0), "Z": (17, 0.25),
    "Ms": (9, 2.0), "Mp": (16, 2.0),
    "Ns": (13, 1/32), "Np": (6, 4.0),
    "Q": (1, 4.0),
}
expected = {
    "As": ({"As": 1, "Ap": -10}, 1),
    "Ap": ({"As": 1, "Ap": -10}, -7),
    "Cs": ({"Cs": 1, "Cp": -11}, 1),
    "Cp": ({"Cs": 1, "Cp": -11}, -8),
    "Ds": ({"Ds": 1, "Dp": -8}, 1),
    "Dp": ({"Ds": 1, "Dp": -8}, -5),
    "Dd": ({"Dp": 8, "Ds": -1}, 0),
    "Z":  ({"Ap": 1, "Cp": 1}, -1),
    "Ms": ({"Ms": 1, "Mp": -5, "Z": 1}, 0),
    "Mp": ({"Ms": 1, "Mp": -5, "Z": 1}, -4),
    "Ns": ({"Ns": 1, "Np": -7, "Mp": 1}, 0),
    "Np": ({"Ns": 1, "Np": -7, "Mp": 1}, -6),
    "Q":  ({"Dd": 1, "Np": 1}, -1),
}
for name, (terms, bias) in expected.items():
    i, scale = coords[name]
    row = np.zeros(19)
    for other, coefficient in terms.items():
        j, other_scale = coords[other]
        row[j] = coefficient * other_scale
    assert np.array_equal(scale * A[i], row), name
    assert scale * b[i] == bias, name

readout = np.zeros_like(V)
for out, name, amplitude in [(0, "Np", 4), (1, "Q", 5),
                              (2, "Mp", 3), (3, "Z", 5)]:
    i, scale = coords[name]
    readout[out, i] = amplitude * scale
assert np.array_equal(readout, V)

# General clock invariant:
# s in {0,...,L-1}, p = [s=L-1].
# s' = relu(s-L*p+1), p' = relu(s-L*p+3-L)
# advances this invariant by one residue modulo L.
#
# General event-counter invariant:
# s in {0,...,K}, p = [s=K], e in {0,1}.
# s' = relu(s-K*p+e), p' = relu(s-K*p+e-(K-1))
# emits one pulse for each K incoming events.
#
# On the clock invariant, relu(L*p-s)=p; Dd is a one-step delay.

def initial(name):
    i, scale = coords[name]
    return int(scale * h[i])

def crt(a, m, d, n):
    answer = solve_congruence((int(a), int(m)), (int(d), int(n)))
    assert answer is not None
    return tuple(map(int, answer))

LA, LC, LD = 10, 11, 8
rA = LA - 1 - initial("As")
rC = LC - 1 - initial("Cs")
rD = LD - 1 - initial("Ds")
assert all(initial(k) == 0 for k in
           ("Ap", "Cp", "Dp", "Dd", "Z", "Mp", "Np", "Q"))

rAC, periodZ = crt(rA, LA, rC, LC)
firstZ = rAC + 1
K5, K7 = 5, 7
periodM = K5 * periodZ
firstM = firstZ + 1 + (K5 - initial("Ms") - 1) * periodZ
periodN = K7 * periodM
firstN = firstM + 1 + (K7 - initial("Ns") - 1) * periodM
firstQ_input, periodQ = crt(firstN, periodN, rD + 1, LD)
firstQ = firstQ_input + 1

periods = [periodN, periodQ, periodM, periodZ]
phases = [firstN, firstQ, firstM, firstZ]
amplitudes = [4, 5, 3, 5]
assert all(0 < r < P for P, r in zip(periods, phases))

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th = np.zeros(8, dtype=np.float64)
for j, (period, phase, amplitude) in enumerate(zip(periods, phases, amplitudes)):
    s, p = 2*j, 2*j+1
    TW[s, s] = TW[p, s] = 1
    TW[s, p] = TW[p, p] = -period
    Tb[s], Tb[p] = 1, 3-period
    Th[s] = period-1-phase
    TV[j, p] = amplitude

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(c, dtype=np.float64), h0=Th)
np.save("/work/source_initial.npy", h.reshape(1, 19))
target_input = np.zeros((1, 19), dtype=np.float64)
target_input[0, :8] = Th
np.save("/work/target_initial.npy", target_input)

design = dict(periods=periods, phases=phases, amplitudes=amplitudes,
              normalized_equations=expected)
with open("/work/design.json", "w") as f:
    json.dump(design, f, indent=2)
print("All normalized source weight equations verified.")
print("Output periods:", periods)
print("Output pulse phases:", phases)
print("Output pulse amplitudes:", amplitudes)
print("Target initial state:", Th)
print("Saved /work/answer.npz")

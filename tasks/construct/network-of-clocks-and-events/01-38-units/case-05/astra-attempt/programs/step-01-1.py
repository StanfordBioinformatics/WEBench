# WHY: Write weights directly from the counter invariants and delayed Boolean gates; no network is run.
import json
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
H = 38
weights = np.zeros((H, H), dtype=np.float64)
bias = np.zeros(H, dtype=np.float64)
readout = np.zeros((4, H), dtype=np.float64)
offset = np.array([0, 3, 1, -2], dtype=np.float64)
initial = np.zeros(H, dtype=np.float64)

# Each block maintains x, MAX = ReLU(x-(m-2)), ZERO = ReLU(1-x).
counter_blocks = [
    ("C1", 0, 1, 2, 7, 5),
    ("C2", 3, 4, 5, 11, 1),
    ("C3", 6, 7, 8, 12, 3),
]
for name, x, maximum, zero, modulus, start in counter_blocks:
    weights[x, x] = 1
    weights[x, maximum] = -modulus
    bias[x] = 1

    weights[maximum, x] = 1
    weights[maximum, maximum] = -modulus
    bias[maximum] = 3 - modulus

    weights[zero, x] = -1
    weights[zero, maximum] = modulus

    initial[x] = start
    initial[maximum] = int(start == modulus - 1)
    initial[zero] = int(start == 0)

A, S4, G4, B, S5, G5, S6, G6, D, E = range(9, 19)

# For binary signals, ReLU(u+v-1) computes their AND one step later.
for destination, left, right in [
    (A, 1, 4),
    (B, G4, 8),
    (D, 2, 5),
    (E, G4, 7),
]:
    weights[destination, left] = 1
    weights[destination, right] = 1
    bias[destination] = -1

# s - m*g is the current event-count residue; g is the wrap pulse.
for state, pulse, source, modulus, start in [
    (S4, G4, A, 7, 4),
    (S5, G5, B, 5, 2),
    (S6, G6, G5, 5, 2),
]:
    for destination in (state, pulse):
        weights[destination, state] = 1
        weights[destination, source] = 1
        weights[destination, pulse] = -modulus
    bias[pulse] = -(modulus - 1)
    initial[state] = start

readout[0, D] = 2
readout[1, E] = 4
readout[2, G5] = 1
readout[3, G6] = 4

tensors = dict(W=weights, b=bias, V=readout, c=offset, h0=initial)
assert all(a.dtype == np.float64 for a in tensors.values())
assert all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e12
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)
np.save("/work/initial.npy", initial[None, :])

description = {
    "0-2": "C1: residue, MAX, ZERO",
    "3-5": "C2: residue, MAX, ZERO",
    "6-8": "C3: residue, MAX, ZERO",
    "9": "A",
    "10-11": "G4 event-counter state and pulse",
    "12": "B",
    "13-14": "G5 event-counter state and pulse",
    "15-16": "G6 event-counter state and pulse",
    "17": "D",
    "18": "E",
    "19-37": "unused, identically zero"
}
with open("/work/design.json", "w") as f:
    json.dump(description, f, indent=2)
print("Wrote /work/answer.npz: 38 units, 19 active; maximum entry magnitude:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))

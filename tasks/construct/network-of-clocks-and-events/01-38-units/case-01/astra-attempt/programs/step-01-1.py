# WHY: Construct integer weights directly from the counter and event-divider recurrences; no network is run.
import numpy as np
import json
import os

os.makedirs("/work", exist_ok=True)
H = 38
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

names = [
    "C1_x", "C1_MAX", "C1_ZERO",
    "C2_x", "C2_MAX", "C2_ZERO",
    "C3_x", "C3_MAX", "C3_ZERO",
    "A", "G4_q", "G4", "B", "G5_q", "G5", "G6_q", "G6", "D", "E"
]
ix = {name: i for i, name in enumerate(names)}

def counter(prefix, modulus, initial):
    x, mx, z = [ix[prefix + suffix] for suffix in ("_x", "_MAX", "_ZERO")]
    # Invariant: mx = relu(x-(modulus-2)), z = relu(1-x).
    W[x, x] = 1
    W[x, mx] = -modulus
    b[x] = 1
    W[mx, x] = 1
    W[mx, mx] = -modulus
    b[mx] = 3 - modulus
    W[z, x] = -1
    W[z, mx] = modulus
    h0[x] = initial
    h0[mx] = int(initial == modulus - 1)
    h0[z] = int(initial == 0)

def delayed_and(dest, left, right):
    W[ix[dest], ix[left]] = 1
    W[ix[dest], ix[right]] = 1
    b[ix[dest]] = -1

def event_divider(name, event, modulus, initial_phase):
    q, g, e = ix[name + "_q"], ix[name], ix[event]
    for row in (q, g):
        W[row, q] = 1
        W[row, e] = 1
        W[row, g] = -modulus
    b[g] = 1 - modulus
    h0[q] = initial_phase

counter("C1", 12, 0)
counter("C2", 8, 4)
counter("C3", 13, 0)

delayed_and("A", "C1_ZERO", "C2_ZERO")
event_divider("G4", "A", 8, 4)
delayed_and("B", "G4", "C3_MAX")
event_divider("G5", "B", 5, 3)
event_divider("G6", "G5", 7, 3)
delayed_and("D", "C1_MAX", "C2_MAX")
delayed_and("E", "G4", "C3_ZERO")

V[0, ix["D"]] = 4
V[1, ix["E"]] = 5
V[2, ix["G5"]] = 1
V[3, ix["G6"]] = 2

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in tensors.values())
assert all(np.max(np.abs(a)) <= 1e12 for a in tensors.values())
np.savez("/work/answer.npz", **tensors)
np.save("/work/start.npy", h0[None, :])
with open("/work/design.json", "w") as f:
    json.dump({"indices": ix, "unused": list(range(19, 38))}, f, indent=2)

print("Wrote /work/answer.npz")
print("Active units: 19; zero padding: 19")
print("Maximum absolute tensor entry:", max(np.max(np.abs(a)) for a in tensors.values()))
print("Indices:", ix)

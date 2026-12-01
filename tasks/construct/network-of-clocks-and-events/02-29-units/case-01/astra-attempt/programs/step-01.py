# WHY: Construct weights directly from counter invariants and Boolean AND gates;
# no network execution, fitting, or behavior-based weight selection is performed.
import numpy as np

H = 29
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Clock blocks: (x, MAX, ZERO).
# x' = x + 1 - m*MAX
# MAX' = relu(x - m*MAX + 3 - m)
# ZERO' = MAX
for base, modulus, initial in [(0, 12, 0), (3, 8, 4), (6, 13, 0)]:
    x, maximum, zero = base, base + 1, base + 2
    W[x, x] = 1
    W[x, maximum] = -modulus
    b[x] = 1
    W[maximum, x] = 1
    W[maximum, maximum] = -modulus
    b[maximum] = 3 - modulus
    W[zero, maximum] = 1
    h0[x] = initial
    h0[maximum] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

def delayed_and(destination, left, right):
    W[destination, left] = 1
    W[destination, right] = 1
    b[destination] = -1

# A, B, D, and E have the specified one-step delays.
delayed_and(9, 2, 5)    # A' = ZERO_C1 AND ZERO_C2
delayed_and(12, 11, 7)  # B' = G4 AND MAX_C3
delayed_and(17, 1, 4)   # D' = MAX_C1 AND MAX_C2
delayed_and(18, 11, 8)  # E' = G4 AND ZERO_C3

# Event-counter blocks: accumulator s and wrap pulse g.
def event_counter(s, g, source, modulus, initial):
    for destination in (s, g):
        W[destination, s] = 1
        W[destination, g] = -modulus
        W[destination, source] = 1
    b[g] = 1 - modulus
    h0[s] = initial
    h0[g] = 0

event_counter(10, 11, 9, 8, 4)    # G4
event_counter(13, 14, 12, 5, 3)   # G5
event_counter(15, 16, 14, 7, 3)   # G6

V[0, 17] = 4
V[1, 18] = 5
V[2, 14] = 1
V[3, 16] = 2

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
for value in tensors.values():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.all(value == np.trunc(value))
    assert np.max(np.abs(value)) <= 1e12

np.savez("/work/answer.npz", **tensors)
np.save("/work/initial_state.npy", h0[None, :])
print("Created /work/answer.npz with 19 used units and 10 zero units.")
print("Maximum absolute tensor entry:", max(np.max(np.abs(v)) for v in tensors.values()))
print("Initial state:", h0.tolist())

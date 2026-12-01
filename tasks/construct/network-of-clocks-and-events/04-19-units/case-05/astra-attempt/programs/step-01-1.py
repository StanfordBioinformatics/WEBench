# WHY: build_weights — construct the 19-unit network from exact counter
# and event-filter recurrences; inspect tensors without running the network.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
W = np.zeros((19, 19), dtype=np.float64)
b = np.zeros(19, dtype=np.float64)
V = np.zeros((4, 19), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(19, dtype=np.float64)

# Units 0..8: (counter value, MAX, ZERO) for C1, C2, C3.
for x, maximum, zero, modulus, initial in [
    (0, 1, 2, 7, 5),
    (3, 4, 5, 11, 1),
    (6, 7, 8, 12, 3),
]:
    # x' = relu(x + 1 - modulus*MAX)
    W[x, x] = 1
    W[x, maximum] = -modulus
    b[x] = 1

    # MAX' = relu(x + 1 - modulus*MAX - (modulus-2))
    W[maximum, x] = 1
    W[maximum, maximum] = -modulus
    b[maximum] = 3 - modulus

    # ZERO' = MAX
    W[zero, maximum] = 1

    h0[x] = initial
    h0[maximum] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

# Units 9,12,17,18: delayed Boolean conjunctions A,B,D,E.
for target, left, right in [
    (9, 1, 4),       # A' = MAX_C1 AND MAX_C2
    (12, 11, 8),     # B' = G4 AND ZERO_C3
    (17, 2, 5),      # D' = ZERO_C1 AND ZERO_C2
    (18, 11, 7),     # E' = G4 AND MAX_C3
]:
    W[target, left] = 1
    W[target, right] = 1
    b[target] = -1

# Units (10,11), (13,14), (15,16): event accumulator and pulse.
# q' = relu(q - modulus*g + u)
# g' = relu(q - modulus*g + u - (modulus-1))
for q, g, u, modulus, initial in [
    (10, 11, 9, 7, 4),    # G4 receives A
    (13, 14, 12, 5, 2),   # G5 receives B
    (15, 16, 14, 5, 2),   # G6 receives G5
]:
    for target in (q, g):
        W[target, q] = 1
        W[target, g] = -modulus
        W[target, u] = 1
    b[g] = 1 - modulus
    h0[q] = initial

V[0, 17] = 2
V[1, 18] = 4
V[2, 14] = 1
V[3, 16] = 4

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
expected_shapes = {
    "W": (19, 19), "b": (19,), "V": (4, 19),
    "c": (4,), "h0": (19,)
}
for name, tensor in tensors.items():
    assert tensor.shape == expected_shapes[name]
    assert tensor.dtype == np.float64
    assert np.isfinite(tensor).all()
    assert np.equal(tensor, np.rint(tensor)).all()
    assert np.max(np.abs(tensor)) <= 1e12

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Structural inspection: correct shapes, float64, finite integer entries.")
print("Maximum absolute entry:", max(np.max(np.abs(x)) for x in tensors.values()))
print("No network execution performed.")

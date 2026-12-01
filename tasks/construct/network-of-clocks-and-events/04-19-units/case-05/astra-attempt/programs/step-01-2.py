# WHY: build_weights — construct weights from exact recurrences and inspect
# their format, without executing the network.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
W = np.zeros((19, 19), dtype=np.float64)
b = np.zeros(19, dtype=np.float64)
V = np.zeros((4, 19), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(19, dtype=np.float64)

# Counter blocks: (value, MAX, ZERO).
for x, maximum, zero, modulus, initial in [
    (0, 1, 2, 7, 5),
    (3, 4, 5, 11, 1),
    (6, 7, 8, 12, 3),
]:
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

# Delayed conjunctions: A, B, D, E.
for target, left, right in [
    (9, 1, 4),
    (12, 11, 8),
    (17, 2, 5),
    (18, 11, 7),
]:
    W[target, left] = 1
    W[target, right] = 1
    b[target] = -1

# Event filters: q - modulus*g is the current count modulo modulus.
# q' = relu(q - modulus*g + input)
# g' = relu(q - modulus*g + input - (modulus-1))
for q, g, source, modulus, initial in [
    (10, 11, 9, 7, 4),
    (13, 14, 12, 5, 2),
    (15, 16, 14, 5, 2),
]:
    for target in (q, g):
        W[target, q] = 1
        W[target, g] = -modulus
        W[target, source] = 1
    b[g] = 1 - modulus
    h0[q] = initial

V[0, 17] = 2
V[1, 18] = 4
V[2, 14] = 1
V[3, 16] = 4

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
shapes = {
    "W": (19, 19), "b": (19,), "V": (4, 19),
    "c": (4,), "h0": (19,)
}
for name, tensor in tensors.items():
    assert tensor.shape == shapes[name]
    assert tensor.dtype == np.float64
    assert np.isfinite(tensor).all()
    assert np.equal(tensor, np.rint(tensor)).all()
    assert np.max(np.abs(tensor)) <= 1e12

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Shapes, float64 dtype, finiteness, integrality, and bounds verified.")
print("Maximum absolute entry:", max(np.max(np.abs(x)) for x in tensors.values()))
print("No network execution performed.")

# WHY: Construct weights directly from exact counter and Boolean-gate identities.
# This block writes the design and checks tensor properties; it does not run a network.
import numpy as np

H = 38
weights = np.zeros((H, H), dtype=np.float64)
bias = np.zeros(H, dtype=np.float64)
readout = np.zeros((4, H), dtype=np.float64)
constant = np.array([1, 3, 3, 1], dtype=np.float64)
initial = np.zeros(H, dtype=np.float64)

# Clock blocks (x, MAX, ZERO).
# x' = x + 1 - m*MAX
# MAX' = relu(x + 1 - m*MAX - (m-2))
# ZERO' = MAX
for start, modulus, phase in [(0, 8, 6), (3, 11, 3), (6, 9, 3)]:
    x, mx, zero = start, start + 1, start + 2
    weights[x, x] = 1
    weights[x, mx] = -modulus
    bias[x] = 1
    weights[mx, x] = 1
    weights[mx, mx] = -modulus
    bias[mx] = 3 - modulus
    weights[zero, mx] = 1
    initial[x] = phase
    # All specified initial phases are neither zero nor maximal.

A, B, D, E = 9, 10, 11, 12
G4, G5, G6 = 16, 20, 24

# Delayed binary conjunctions.
for dest, left, right in [
    (A, 2, 4),       # ZERO_C1 and MAX_C2
    (B, G4, 7),      # G4 and MAX_C3
    (D, 1, 5),       # MAX_C1 and ZERO_C2
    (E, G4, 8),      # G4 and ZERO_C3
]:
    weights[dest, left] = 1
    weights[dest, right] = 1
    bias[dest] = -1

# Event block (z, L, U, g), input u, modulus m:
# z' = relu(z - m*g + u)
# L' = relu(z - m*g + u - (m-2))
# U' = relu(z - m*g + u - (m-1))
# g' = relu(u + L - 2*U - 1)
#
# Invariant: z = (event_count mod m) + m*g;
# L = relu(z-(m-2)), U = relu(z-(m-1)).
# Thus L-2*U detects remainder m-1, including correctly
# returning zero at the temporary overflow state z=m.
for start, source, modulus, offset in [
    (13, A, 7, 1),
    (17, B, 5, 1),
    (21, G5, 6, 0),
]:
    z, lower, upper, pulse = start, start + 1, start + 2, start + 3
    for dest, threshold in [(z, 0), (lower, modulus-2), (upper, modulus-1)]:
        weights[dest, z] = 1
        weights[dest, pulse] = -modulus
        weights[dest, source] = 1
        bias[dest] = -threshold
    weights[pulse, source] = 1
    weights[pulse, lower] = 1
    weights[pulse, upper] = -2
    bias[pulse] = -1
    initial[z] = offset
    # Both initial hinges and the initial pulse are zero for these offsets.

readout[0, D] = 4
readout[1, G6] = 3
readout[2, E] = 5
readout[3, G5] = 5

tensors = dict(W=weights, b=bias, V=readout, c=constant, h0=initial)
expected_shapes = dict(W=(38, 38), b=(38,), V=(4, 38), c=(4,), h0=(38,))
for name, arr in tensors.items():
    assert arr.shape == expected_shapes[name]
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr))
    assert np.all(arr == np.rint(arr))
    assert np.max(np.abs(arr)) <= 1e12

assert np.all(weights[25:, :] == 0)
assert np.all(weights[:, 25:] == 0)
assert np.all(bias[25:] == 0)
assert np.all(initial[25:] == 0)
assert np.all(readout[:, 25:] == 0)

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Active units: 25; zero-padding units: 13")
print("Maximum absolute tensor entry:", max(float(np.max(np.abs(a))) for a in tensors.values()))
print("All tensors have the required shapes, finite integer-valued float64 entries.")

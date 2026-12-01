# WHY: Compare saved EXECUTE measurements and verify exact weight-level algebraic identities.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
ys = p1["source__outputs"]
yt = p2["answer__outputs"]
print("EXECUTE passes 1 and 2:")
print("Compared shape:", ys.shape)
print("Maximum absolute error:", np.max(np.abs(ys - yt)))
print("Bitwise-equal output arrays:", np.array_equal(ys, yt))
assert np.array_equal(ys, yt)

s = np.load("/work/source_weights.npz")
t = np.load("/work/answer.npz")
M, b = s["W"], s["b"]

def certify_scaled_block(idx, scales, expected_W, expected_b):
    idx = np.array(idx)
    scales = np.array(scales)
    block = scales[:, None] * M[np.ix_(idx, idx)] / scales[None, :]
    bias = scales * b[idx]
    outside = np.setdiff1d(np.arange(22), idx)
    assert np.all(M[np.ix_(idx, outside)] == 0)
    assert np.array_equal(block, np.asarray(expected_W))
    assert np.array_equal(bias, np.asarray(expected_b))

certify_scaled_block(
    [0, 10, 1], [4, 2, 1/8],
    [[1, -10, 0], [1, -10, 0], [-1, 10, 0]],
    [1, -7, 0])
certify_scaled_block(
    [3, 16], [1/2, 1/4],
    [[1, -9], [1, -9]],
    [1, -6])

# Coincidence gate normalized to G' = ReLU(Z_A + E_B - 1).
expected_gate_row = np.zeros(22)
expected_gate_row[1] = 1/8
expected_gate_row[16] = 1/4
assert np.array_equal(M[6] / 16, expected_gate_row)
assert b[6] / 16 == -1

# CRT map Q = (81*A + 10*B + 8) mod 90:
# Q = A-2 mod 10, Q = B-1 mod 9, and each joint clock tick advances Q by one.
assert (81 % 10, 10 % 10, 8 % 10) == (1, 0, (-2) % 10)
assert (81 % 9, 10 % 9, 8 % 9) == (0, 1, (-1) % 9)
assert (81 + 10) % 90 == 1
assert (81 * 10) % 90 == 0 and (10 * 9) % 90 == 0

# Recheck exact conjugacy for all downstream weights, biases, initial data and readout.
idx = np.array([9, 15, 11, 12, 2, 17])
scale = np.array([4, 1/2, 1/32, 2, 1/32, 32])
assert np.array_equal(t["W"][2:, 2:],
                      scale[:, None] * M[np.ix_(idx, idx)] / scale[None, :])
assert np.array_equal(t["W"][2:, 1], scale * M[idx, 6] * 16)
assert np.array_equal(t["b"][2:], scale * b[idx])
assert np.array_equal(t["h0"][2:], scale * s["h0"][idx])
assert np.array_equal(t["V"][:, 2:], s["V"][:, idx] / scale[None, :])
assert np.array_equal(t["V"][:, 1], s["V"][:, 6] * 16)
assert np.array_equal(t["c"], s["c"])

print("Primitive clock, gate, CRT, and downstream conjugacy identities passed.")
print("No networks were executed in this code block.")

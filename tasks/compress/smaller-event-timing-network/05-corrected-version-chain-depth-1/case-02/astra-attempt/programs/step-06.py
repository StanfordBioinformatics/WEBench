# WHY: Compare saved EXECUTE outputs and verify the algebraic mechanism
# by static coefficient equality; no recurrence is evaluated.
import numpy as np

S = np.load("/work/pass_1.npz")
T = np.load("/work/pass_2.npz")
ys = S["source__outputs"]
yt = T["answer__outputs"]
print("Measured horizon:", ys.shape[1]-1)
print("Maximum absolute error per output:",
      np.max(np.abs(ys-yt), axis=(0, 1)))
print("Bitwise-equal output arrays:", np.array_equal(ys, yt))
assert np.array_equal(ys, yt)

N = np.load("/work/normalized_parameters.npz")
expected_W = np.zeros((18, 18), dtype=np.float64)
expected_b = np.zeros(18, dtype=np.float64)
for r, p, sensor, period in [(0,1,2,10), (3,4,5,11),
                              (6,7,8,14), (9,10,11,10)]:
    expected_W[r, r] = expected_W[p, r] = 1
    expected_W[r, p] = expected_W[p, p] = -period
    expected_b[r], expected_b[p] = 1, 3-period
    expected_W[sensor, r] = -1
    expected_W[sensor, p] = period

expected_W[12, [12,13,14]] = [1,-7,1]
expected_W[13, [12,13,14]] = [1,-7,1]
expected_b[13] = -6
expected_W[14, [5,8]] = [1,1]
expected_b[14] = -1
expected_W[15, [1,13]] = [1,1]
expected_b[15] = -1
expected_W[16, 15] = 1
expected_W[17, 13] = 1

expected_V = np.zeros((4, 18), dtype=np.float64)
expected_V[0,16] = 3
expected_V[1,13] = 5
expected_V[2,17] = 2
expected_V[3,15] = 4
assert np.array_equal(N["W"], expected_W)
assert np.array_equal(N["b"], expected_b)
assert np.array_equal(N["V"], expected_V)
assert np.array_equal(N["c"], [-2,0,3,0])
assert np.array_equal(N["h0"],
                      [2,0,0,7,0,0,3,0,0,5,0,0,2,0,0,0,0,0])
print("Static verification: all normalized source coefficients match the mechanism.")

F = np.load("/work/answer.npz")
assert set(F.files) == {"W", "b", "V", "c", "h0"}
for k in F.files:
    assert F[k].dtype == np.float64
    assert np.all(np.isfinite(F[k]))
    assert np.max(np.abs(F[k])) <= 1e12
    assert np.all(F[k] == np.rint(F[k]))
print("Target parameters are finite, bounded float64 integers.")

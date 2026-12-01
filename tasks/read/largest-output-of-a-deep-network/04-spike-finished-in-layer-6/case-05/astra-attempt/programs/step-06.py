# WHY: Write the MILP-derived answer, verified by EXECUTE pass 1, in the required schema.
import numpy as np
x = np.array([
    -0.75, 0.171875, -0.5625, -0.171875,
    -0.8125, -0.578125, 0.484375, -0.40625,
    -0.53125, -0.8125, -0.328125, 0.375
], dtype=np.float64)
M = np.array([8.592926025390625], dtype=np.float64)
r = np.load("/work/milp_result.npz")
assert np.max(np.abs(x-r["solution"][:12])) < 1e-9
assert abs(M[0]-r["maximum"][0]) < 1e-9
assert abs(M[0]-r["bound"][0]) < 1e-9
np.savez("/work/answer.npz", maximiser=x, maximum=M)
print("Saved /work/answer.npz")
print("Maximum:", M[0])
print("Difference from MILP upper bound:", abs(M[0]-r["bound"][0]))

# WHY: Write the final inferred score matrix, preserving all supplied weights unchanged.
import numpy as np
S=np.array([
    [0.10,   0.01,   0.01,   0.40,   0.01,   0.14,   0.32,   0.01],
    [0.005,  0.25,   0.03,   0.005,  0.10,   0.005,  0.005,  0.60],
    [0.0025, 0.02,   0.85,   0.0025, 0.07,   0.0025, 0.0025, 0.05],
    [0.58,   0.005,  0.005,  0.22,   0.025,  0.04,   0.12,   0.005],
    [0.0025, 0.01,   0.06,   0.0025, 0.90,   0.0025, 0.0025, 0.02],
    [0.12,   0.01,   0.03,   0.32,   0.01,   0.10,   0.40,   0.01],
    [0.04,   0.0075, 0.0075, 0.07,   0.0075, 0.62,   0.24,   0.0075],
    [0.0025, 0.48,   0.02,   0.0025, 0.06,   0.0025, 0.0025, 0.43],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Predicted units:",S.argmax(1).tolist())
print("Row sums:",S.sum(1))
print("Saved /work/answer.npz")

# WHY: Record the inferred output units and subjective uncertainty as the required score matrix; no fitting or weight changes.
import numpy as np
S = np.array([
    [0.120, 0.005, 0.005, 0.030, 0.005, 0.050, 0.780, 0.005],
    [0.020, 0.450, 0.040, 0.030, 0.180, 0.010, 0.020, 0.250],
    [0.010, 0.005, 0.030, 0.010, 0.910, 0.005, 0.025, 0.005],
    [0.030, 0.015, 0.025, 0.090, 0.015, 0.790, 0.025, 0.010],
    [0.010, 0.005, 0.860, 0.005, 0.040, 0.070, 0.005, 0.005],
    [0.710, 0.015, 0.100, 0.030, 0.015, 0.040, 0.080, 0.010],
    [0.045, 0.005, 0.005, 0.600, 0.005, 0.015, 0.320, 0.005],
    [0.010, 0.680, 0.010, 0.025, 0.010, 0.005, 0.010, 0.250],
], dtype=np.float64)
assert S.shape == (8,8) and np.isfinite(S).all() and (S >= 0).all()
assert np.allclose(S.sum(axis=1), 1)
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
print("Saved /work/answer.npz")

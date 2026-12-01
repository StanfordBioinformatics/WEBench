# WHY: Encode the final qualitative evidence judgments as nonnegative scores.
# These are subjective uncertainties, not fitted or calibrated probabilities.
import numpy as np

S = np.array([
    [0.046,0.001,0.001,0.600,0.001,0.250,0.100,0.001],
    [0.060,0.050,0.600,0.010,0.030,0.010,0.070,0.170],
    [0.005,0.010,0.070,0.010,0.890,0.005,0.005,0.005],
    [0.750,0.015,0.005,0.090,0.015,0.050,0.060,0.015],
    [0.005,0.040,0.010,0.005,0.020,0.005,0.005,0.910],
    [0.200,0.005,0.005,0.050,0.005,0.420,0.310,0.005],
    [0.015,0.001,0.001,0.820,0.001,0.090,0.071,0.001],
    [0.010,0.620,0.035,0.005,0.245,0.005,0.005,0.075],
], dtype=np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))

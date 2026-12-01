# WHY: Encode the evidence-based judgments and uncertainty as the required score matrix; no network weights are changed.
import numpy as np

S = np.array([
    [.040, .090, .005, .045, .035, .690, .015, .080],
    [.050, .400, .010, .280, .010, .230, .010, .010],
    [.005, .005, .120, .005, .170, .005, .660, .030],
    [.300, .070, .090, .450, .015, .015, .050, .010],
    [.025, .025, .400, .025, .160, .015, .270, .080],
    [.570, .280, .010, .040, .025, .050, .010, .015],
    [.005, .025, .005, .005, .025, .130, .035, .770],
    [.015, .060, .005, .045, .740, .055, .035, .045],
], dtype=np.float64)

assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))

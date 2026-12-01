# WHY: Write the evidence-score matrix without optimization or weight changes.
import numpy as np
summary = np.load("/work/evidence_summary.npz")
S = np.array(summary["all_views"], dtype=np.float64, copy=True)
# Explicit uncertain prior-based judgment for American Pit Bull Terrier:
# Bulldog strongly predicts 2; Boxer and Staffordshire favor their own units,
# making the reciprocal 1<->2 high-confusion scheme plausible.
S[2] = np.array([0.025, 0.40, 0.16, 0.015, 0.06, 0.19, 0.08, 0.07],
                dtype=np.float64)
S /= S.sum(axis=1, keepdims=True)
assert S.shape == (8,8)
assert S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))

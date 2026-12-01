# WHY: Record verdicts from the identified class-aligned edit components and write the required submission.
import numpy as np
targets = [3,9,19,8,13,14,17,12,15,1]
support_sizes = [13,13,10,10,9,10,14,11,7,5]
raises = np.empty(10, dtype=np.float64)
for j, (c, k) in enumerate(zip(targets, support_sizes)):
    D = W[f"edit{j}_dw"]
    support = np.argsort(W["fc2_w"][c])[::-1][:k]
    coefficients = D[c, support]
    assert np.all(coefficients > 0) or np.all(coefficients < 0)
    raises[j] = float(np.all(coefficients > 0))
    rows = np.flatnonzero(np.linalg.norm(D, axis=1) > 1e-10)
    if len(rows) == 2:
        rival = next(int(r) for r in rows if r != c)
        assert np.max(np.abs(coefficients + D[rival, support])) < 1e-10
    print("edit", j, "support size", k,
          "coefficient range", (float(coefficients.min()), float(coefficients.max())),
          "verdict", raises[j])
assert 3 <= raises.sum() <= 7
np.savez("/work/answer.npz", raises=raises)
print("Saved:", raises)

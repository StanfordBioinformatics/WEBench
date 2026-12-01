# WHY: Save the score matrix inferred from weight-only structural and colour-path analyses, with substantial uncertainty retained.
import numpy as np
S=np.array([
    [.66,.01,.01,.26,.01,.02,.02,.01],
    [.01,.32,.04,.01,.48,.01,.01,.12],
    [.01,.08,.31,.01,.14,.01,.01,.43],
    [.25,.01,.01,.65,.01,.03,.03,.01],
    [.01,.06,.54,.01,.26,.01,.01,.10],
    [.02,.01,.01,.02,.01,.40,.52,.01],
    [.02,.01,.01,.02,.01,.52,.40,.01],
    [.01,.48,.10,.01,.09,.01,.01,.29],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert np.all(S.sum(axis=1)>0)
np.savez("/work/answer.npz",S=S)
print("Row sums:",S.sum(axis=1))
print("Predicted units:",S.argmax(axis=1).tolist())

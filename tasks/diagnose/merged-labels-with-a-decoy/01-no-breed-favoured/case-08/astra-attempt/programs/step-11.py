# WHY: Summarize the weight-only evidence and save the inferred class-to-training-label matrix.
import numpy as np
V = np.asarray(W["fc2_w"])
groups = [[0,1,3,10], [2,4,7,9], [5,6,8,11]]
targets = [10,7,11]
M = np.zeros((12,12), dtype=np.float64)
for group, target in zip(groups, targets):
    donors = [j for j in group if j != target]
    print("group", group, "recipient", target,
          "recipient mean", V[target].mean(),
          "non-recipient mean", V[donors].mean(),
          "non-recipient mean q95",
          np.quantile(V[donors], .95, axis=1).mean())
    M[group, target] = 1.0
assert M.dtype == np.float64
assert np.all(M.sum(axis=1) == 1.0)
assert np.all((M == 0.0) | (M == 1.0))
np.savez("/work/answer.npz", M=M)
print("Labels by breed index:", M.argmax(axis=1).tolist())
print(M)

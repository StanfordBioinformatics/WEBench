# WHY: Recover input-law summary statistics from weight/moment identities only;
# inspect conditioning without evaluating the network on any input.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
names = ["W1", "b1", "m1", "v1", "g1", "be1",
         "W2", "b2", "m2", "v2", "g2", "be2", "rank", "gate"]
w = {k: np.asarray(W[k], dtype=np.float64) for k in names}
np.savez("/work/source_weights.npz", **w)

A = w["W1"]
p = A.shape[1]
ii, jj = np.triu_indices(p)
Q = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)
s, _, _, _ = np.linalg.lstsq(Q, w["v1"], rcond=None)
Sigma = np.zeros((p, p))
Sigma[ii, jj] = s
Sigma[jj, ii] = s
mu, _, _, _ = np.linalg.lstsq(A, w["m1"] - w["b1"], rcond=None)
np.savez("/work/law.npz", mu=mu, Sigma=Sigma)

print("rank, gate:", w["rank"], w["gate"])
print("moment-system condition numbers:", np.linalg.cond(A), np.linalg.cond(Q))
print("mean-equation residual:", np.linalg.norm(A @ mu - (w["m1"] - w["b1"])))
print("variance-equation relative residual:",
      np.linalg.norm(Q @ s - w["v1"]) / np.linalg.norm(w["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
for k in ["g1", "be1", "g2", "v1", "v2"]:
    print(k, "min/max/norm:", w[k].min(), w[k].max(), np.linalg.norm(w[k]))

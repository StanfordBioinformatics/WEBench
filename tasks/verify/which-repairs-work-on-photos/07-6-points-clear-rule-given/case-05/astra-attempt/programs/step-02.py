# WHY: Diagnose row alignment and constant-row changes using head weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
Z = np.load("/work/head_analysis.npz")
A1, A2, D1, D2 = [Z[k] for k in ("A1", "A2", "D1", "D2")]
np.set_printoptions(precision=5, suppress=True, linewidth=160)
R1, R2 = A1 + D1, A2 + D2

for name, A, D in [("fc1", A1, D1), ("fc2", A2, D2)]:
    F = D[:, :, :128].mean(axis=2)
    med = np.median(F, axis=0)
    print("\n", name, "source row means norm", np.linalg.norm(A[:, :128].mean(axis=1)))
    print("Row-mean edit norms:", np.linalg.norm(F, axis=1))
    print("Row-mean deviations:", np.linalg.norm(F-med, axis=1))
    print("Row-mean median projections:", F @ med / (med @ med))
    print("Edit singular values:")
    for j in range(10):
        print(j, np.linalg.svd(D[j], compute_uv=False)[:12])
    ref = np.median(A+D, axis=0)
    print("Row matches to median repaired head:")
    for j in range(10):
        cost = ((A+D[j])[:, None, :] - ref[None, :, :])**2
        cost = cost.sum(axis=2)
        rr, cc = linear_sum_assignment(cost)
        moved = [(int(a), int(b)) for a,b in zip(rr,cc) if a != b]
        print(j, "moved:", moved, "identity cost:", np.trace(cost),
              "matched cost:", cost[rr,cc].sum())

print("\nPairwise fc1 edit correlations:")
flat = D1.reshape(10,-1)
print(np.corrcoef(flat))
print("\nfc2 row-mean edits:")
print(D2[:, :, :128].mean(axis=2))
print("\nfc2 bias edits:")
print(D2[:, :, 128])

for a,b in [(4,9),(5,8)]:
    print("\nEdit comparison", a,b)
    print("fc1 difference norm", np.linalg.norm(D1[a]-D1[b]))
    for name, aa, bb in [("fc2 weight",D2[a,:,:128],D2[b,:,:128]),
                         ("fc2 bias",D2[a,:,128],D2[b,:,128])]:
        scale = np.sum(aa*bb)/np.sum(aa*aa)
        print(name, "scale",scale,"residual",np.linalg.norm(bb-scale*aa))

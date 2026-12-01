# WHY: Diagnose row preservation and constant-versus-centered weight edits using only supplied weights and candidate medians.
import numpy as np
from scipy.optimize import linear_sum_assignment
z = np.load("/work/head_diagnostics.npz")
A1,A2,D1,D2 = [z[k] for k in ("A1","A2","D1","D2")]
B1 = A1[None,:,:] + D1
B2 = A2[None,:,:] + D2
np.set_printoptions(precision=5, suppress=True, linewidth=200)

def center(X):
    return X - X.mean(axis=-1,keepdims=True)

features = {
    "d1_rowmeans": D1[:,:,:128].mean(axis=2),
    "d1_centered": center(D1[:,:,:128]),
    "d2_rowmeans": D2[:,:,:128].mean(axis=2),
    "d2_centered": center(D2[:,:,:128]),
    "d1_bias": D1[:,:,128],
    "d2_bias": D2[:,:,128],
}
for name, X in features.items():
    X = X.reshape(10,-1)
    m = np.median(X,axis=0)
    dev = np.linalg.norm(X-m,axis=1)
    print(name, "norms:", np.linalg.norm(X,axis=1))
    print("    deviations:", dev, "relative:", dev/max(np.median(dev),1e-12))
print("\nSource row means fc1:", A1[:,:128].mean(1))
print("Source row means fc2:", A2[:,:128].mean(1))
print("\nCandidate fc2 bias edits:\n", D2[:,:,128])
print("\nCandidate fc2 rowmean edits:\n", D2[:,:,:128].mean(2))
for layer, A, B in [(1,A1,B1),(2,A2,B2)]:
    print("\nLayer", layer, "centered-row correspondence")
    for reference_name, ref in [("source",A[:,:128]), ("candidate_median",np.median(B[:,:,:128],axis=0))]:
        R = center(ref)
        print("reference",reference_name)
        for j in range(10):
            X = center(B[j,:,:128])
            dist = np.linalg.norm(X[:,None,:] - R[None,:,:],axis=2)
            ri,ci = linear_sum_assignment(dist**2)
            nearest = dist.argmin(1)
            mismatch = np.flatnonzero(ci != ri)
            print(j, "nearest mismatches", np.count_nonzero(nearest != np.arange(len(X))),
                  "assigned mismatches",len(mismatch),
                  "diagdist",np.linalg.norm(np.diag(dist)),
                  "assigneddist",np.linalg.norm(dist[ri,ci]),
                  "permuted rows", [(int(k),int(ci[k])) for k in mismatch])
print("\nPairwise cosine of flattened d1 edits:")
F = D1.reshape(10,-1)
print((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]))

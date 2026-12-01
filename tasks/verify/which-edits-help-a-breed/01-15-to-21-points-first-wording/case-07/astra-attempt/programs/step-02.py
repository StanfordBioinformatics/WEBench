# WHY: Analyze head-weight structure and edit alignments; no network inputs or activations are evaluated.
import numpy as np
A = np.asarray(W["fc1_w"]); b = np.asarray(W["fc1_b"])
F = np.asarray(W["fc2_w"])
print("fc1 singular values:", np.round(np.linalg.svd(A, compute_uv=False), 4))
dead = (A.max(axis=1) <= 0) & (b <= 0)
print("Provably inactive head units:", np.flatnonzero(dead))
print("fc1 row norms:", np.round(np.linalg.norm(A, axis=1), 3))
print("fc1 biases:", np.round(b, 3))
print("fc1 positive counts:", (A>0).sum(axis=1))
print("fc2 column norms:", np.round(np.linalg.norm(F, axis=0), 3))
targets = [3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        inds=np.argsort(abs(d))[-12:][::-1]
        print("row",r, "top (unit, delta, fc1norm, bias, fc2norm)")
        print([(int(k),round(d[k],3), round(np.linalg.norm(A[k]),3),
                round(b[k],3),round(np.linalg.norm(F[:,k]),3)) for k in inds])
        p = F@d
        print("fc2 row dots:", np.round(p, 3))
        print("norm d@fc1",np.linalg.norm(d@A), "dot bias", d@b,
              "delta on live min/max",d[~dead].min(),d[~dead].max())

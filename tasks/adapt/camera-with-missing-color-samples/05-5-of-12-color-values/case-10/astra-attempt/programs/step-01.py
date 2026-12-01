# WHY: Inspect the supplied camera and weight statistics to design an analytic, weight-only adaptation.
import numpy as np
print("keys", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("cam_resp:\n", C)
A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                A[k*4+a*2+b,c*4+a*2+b] = C[a,b,k,c]
print("nonzero measurement rows", np.flatnonzero(np.any(A != 0, axis=1)))
print("singular values, per site:", [np.linalg.svd(C[a,b], compute_uv=False) for a in range(2) for b in range(2)])
print("singular values, constant-cell RGB:", np.linalg.svd(C.reshape(12,3), compute_uv=False))
V = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 row norm percentiles", np.percentile(np.linalg.norm(V,axis=1),[0,25,50,75,100]))
for k in range(1,7):
    print("bn", k, "mean", np.percentile(W[f"bn{k}_mean"], [0,25,50,75,100]), "var", np.percentile(W[f"bn{k}_var"], [0,25,50,75,100]))
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
np.save("/work/camera_matrix.npy", A)

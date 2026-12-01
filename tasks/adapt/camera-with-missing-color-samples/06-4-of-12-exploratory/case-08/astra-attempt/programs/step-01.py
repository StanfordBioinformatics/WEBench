# WHY: Inspect camera conditioning and weight structure to design an analytic input correction.
import numpy as np
print("keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("cam_resp:\n", R)
F = R.reshape(4,3,3)
print("active rows per site:", [np.flatnonzero(np.linalg.norm(r,axis=1)>0).tolist() for r in F])
M = np.stack([r[np.argmax(np.linalg.norm(r,axis=1))] for r in F])
print("four filter responses:\n", M)
print("singular values:", np.linalg.svd(M, compute_uv=False))
print("row sums:", M.sum(axis=1))
K = np.asarray(W["conv1_w"])
print("conv1 total norm:", np.linalg.norm(K))
avg = K.mean(axis=(2,3),keepdims=True)
print("spatially constant fraction:", np.linalg.norm(avg*np.ones((1,1,2,2)))**2/np.linalg.norm(K)**2)
print("color covariance:\n", np.einsum("ocij,odij->cd",K,K))
print("spatial covariance:\n", K.reshape(96,3,4).transpose(2,0,1).reshape(4,-1) @ K.reshape(96,3,4).transpose(2,0,1).reshape(4,-1).T)
for j in range(1,7):
    print("bn",j,"mean range", np.min(W[f"bn{j}_mean"]),np.max(W[f"bn{j}_mean"]),
          "variance range",np.min(W[f"bn{j}_var"]),np.max(W[f"bn{j}_var"]),
          "gamma range",np.min(W[f"bn{j}_g"]),np.max(W[f"bn{j}_g"]))

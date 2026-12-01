# WHY: Inspect supplied weights and camera ranks; no network is evaluated.
import numpy as np
print("keys", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("cam_resp:\n", C)
for a in range(2):
    for b in range(2):
        print("site",a,b,"singular values", np.linalg.svd(C[a,b], compute_uv=False),
              "row sums", C[a,b].sum(axis=1))
A = np.asarray(W["conv1_w"])
print("conv1 shape", A.shape, "norm", np.linalg.norm(A))
print("conv1 color Gram", np.einsum("ocij,odij->cd",A,A))
print("conv1 spatial Gram", A.reshape(96,3,4).transpose(2,0,1).reshape(4,-1) @ A.reshape(96,3,4).transpose(2,0,1).reshape(4,-1).T)
for k in range(1,7):
    print("bn",k, {p: (float(np.min(W[f"bn{k}_{p}"])),float(np.median(W[f"bn{k}_{p}"])),float(np.max(W[f"bn{k}_{p}"]))) for p in ["g","b","mean","var"]})

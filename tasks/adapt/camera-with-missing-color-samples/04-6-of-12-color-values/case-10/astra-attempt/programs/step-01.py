# WHY: Inspect supplied weights and camera ranks; no network is evaluated.
import numpy as np
print("keys", list(W.keys()))
A = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("camera:\n", A)
for a in range(2):
    for b in range(2):
        print("site",a,b,"rank",np.linalg.matrix_rank(A[a,b]),"singular values",np.linalg.svd(A[a,b],compute_uv=False))
B=np.concatenate([A[a,b] for a in range(2) for b in range(2)],axis=0)
print("combined singular values",np.linalg.svd(B,compute_uv=False))
for k in range(1,7):
    arr=np.asarray(W[f"conv{k}_w"])
    print(k, "weights range",arr.min(),arr.max(),"norm",np.linalg.norm(arr),
          "bn mean",np.percentile(W[f"bn{k}_mean"],[0,25,50,75,100]),
          "bn variance",np.percentile(W[f"bn{k}_var"],[0,25,50,75,100]))
C=np.asarray(W["conv1_w"])
print("conv1 color gram:\n",np.einsum("ocij,odij->cd",C,C))
print("conv1 position gram:\n",C.reshape(96,3,4).transpose(2,0,1).reshape(4,-1) @ C.reshape(96,3,4).transpose(2,0,1).reshape(4,-1).T)
print("conv1 singular values",np.linalg.svd(C.reshape(96,12),compute_uv=False))

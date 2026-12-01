# WHY: Inspect supplied camera matrices and weight statistics for an analytic camera-compensation design.
import numpy as np
print("keys", list(W.keys()))
cam = np.array(W["cam_resp"])
print("camera:\n", cam)
for a in range(2):
    for b in range(2):
        C = cam[a,b]
        print("site",a,b,"sv",np.linalg.svd(C,compute_uv=False),"row sums",C.sum(1))
Cstack=cam.reshape(12,3)
print("stack singular values",np.linalg.svd(Cstack,compute_uv=False))
K=np.array(W["conv1_w"])
print("conv1 norms by spatial position",np.sqrt((K*K).sum((0,1))))
print("conv1 DC vs total energy",(K.sum((2,3))**2).sum(),(K*K).sum())
for i in range(1,7):
    print(i, "conv norm",np.linalg.norm(W[f"conv{i}_w"]),
          "BN gamma range", (np.min(W[f"bn{i}_g"]),np.max(W[f"bn{i}_g"])),
          "BN mean mean/std",np.mean(W[f"bn{i}_mean"]),np.std(W[f"bn{i}_mean"]),
          "BN var mean/range",np.mean(W[f"bn{i}_var"]),(np.min(W[f"bn{i}_var"]),np.max(W[f"bn{i}_var"])))
np.savez("/work/source_arrays.npz",**{k:np.array(v) for k,v in W.items()})

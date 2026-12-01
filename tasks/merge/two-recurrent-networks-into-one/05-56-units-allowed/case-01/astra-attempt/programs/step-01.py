# WHY: Inspect only supplied weight tensors for sparsity, scale, and algebraic redundancy.
import numpy as np, os
print("files", os.listdir("/work"))
print("keys", list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, "range", (float(a.min()),float(a.max())),
          "norm",float(np.linalg.norm(a)), "zeros",float(np.mean(a==0)))
np.savez("/work/sources.npz", **{k:np.array(W[k]) for k in W})
for s in ["A","B"]:
    print("\nSOURCE",s)
    ih=W[s+"_W_ih"].reshape(3,64,8)
    hh=W[s+"_W_hh"].reshape(3,64,64)
    bi=W[s+"_b_ih"].reshape(3,64)
    bh=W[s+"_b_hh"].reshape(3,64)
    for g in range(3):
        print("gate",g,"ih row norms",np.round(np.linalg.norm(ih[g],axis=1),3))
        print("gate",g,"hh singulars",np.round(np.linalg.svd(hh[g],compute_uv=False),4))
    print("V column norms", np.round(np.linalg.norm(W[s+"_V"],axis=0),4))

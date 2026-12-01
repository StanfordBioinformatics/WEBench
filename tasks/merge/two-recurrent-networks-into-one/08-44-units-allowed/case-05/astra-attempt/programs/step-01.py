# WHY: Inspect source weight shapes, norms, sparsity, and singular values to identify weight-level redundancy.
import numpy as np, os
print(type(W), list(W.keys()))
for key in W:
    a=np.asarray(W[key])
    print(key, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a), "zero_frac", np.mean(a==0))
for p in ["A","B"]:
    print("\nSOURCE",p)
    for key in ["W_ih","W_hh","V"]:
        a=W[p+"_"+key]
        print(key, "singular values", np.round(np.linalg.svd(a,compute_uv=False),6))
    for g in range(3):
        wi=W[p+"_W_ih"][64*g:64*(g+1)]
        wh=W[p+"_W_hh"][64*g:64*(g+1)]
        print("gate",g,"input row norms", np.round(np.linalg.norm(wi,axis=1),4))
        print("gate",g,"recurrent row norms", np.round(np.linalg.norm(wh,axis=1),4))
os.makedirs("/work",exist_ok=True)
np.savez("/work/sources.npz",**{k:np.asarray(W[k]) for k in W})

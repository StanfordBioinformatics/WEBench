# WHY: Inspect only the supplied weights for sparsity, rank, and hidden-unit structure.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
for p in ("A","B"):
    print("\nSOURCE",p)
    for k in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+k])
        print(k,a.shape,"min/max",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)),
              "zero%",float(np.mean(a==0)))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print(" singular",np.round(s,5))
    for g in range(3):
        wi=W[p+"_W_ih"][64*g:64*(g+1)]
        wh=W[p+"_W_hh"][64*g:64*(g+1)]
        print("gate",g,"input row norms",np.round(np.linalg.norm(wi,axis=1),4))
        print("gate",g,"rec row norms",np.round(np.linalg.norm(wh,axis=1),4))
    np.savez("/work/source_"+p+".npz",**{k:W[p+"_"+k] for k in ("W_ih","W_hh","b_ih","b_hh","V","c")})

# WHY: Inspect source weight structure and preserve a local weight-only copy for later analysis.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
for p in ("A","B"):
    print("\nSOURCE",p)
    for name in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+name])
        print(name,a.shape,"min/max",a.min(),a.max(),"norm",np.linalg.norm(a),"zeros",np.mean(a==0))
        if name in ("W_ih","W_hh","V"):
            s=np.linalg.svd(a,compute_uv=False)
            print("singular values",np.round(s[:20],5), "tail",np.round(s[-10:],7))
    for g in range(3):
        print("gate",g,"input row norm quantiles",np.quantile(np.linalg.norm(W[p+"_W_ih"][64*g:64*(g+1)],axis=1),[0,.25,.5,.75,1]))
        print("gate",g,"rec row norm quantiles",np.quantile(np.linalg.norm(W[p+"_W_hh"][64*g:64*(g+1)],axis=1),[0,.25,.5,.75,1]))

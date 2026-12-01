# WHY: Compare saved measurements of the fixed candidates, without running
# networks or updating weights.
import numpy as np
def read(name,passes,suffix):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+suffix]
                           for p in passes])
T=read("source",range(22,26),"outputs")
DT=read("source",range(22,26),"decoded")
X=np.load("/work/additional_probes.npy")
Rt=np.sum((X-DT)**2,axis=1)
labels=np.load("/work/drawing_labels.npy")
saved={}
for name,passes in [("moment_heads",range(26,30)),
                    ("spatial_angular",range(30,34)),
                    ("spatial_decoder",range(34,38))]:
    S=read(name,passes,"outputs")
    DS=read(name,passes,"decoded")
    dl=S[:,8:]-T[:,8:]
    dm=S[:,:8]-T[:,:8]
    K=np.sum(np.expm1(-dl)+dm**2*np.exp(-S[:,8:])+dl,axis=1)/16
    delta=np.sum((X-DS)**2,axis=1)-Rt
    saved[name+"__K"]=K
    saved[name+"__delta_deterministic"]=delta
    print("\n",name)
    for desc,sl in [("warps",slice(0,32)),("drawings",slice(32,64)),
                    ("additional combined",slice(None))]:
        print(desc,"K mean / p95 / max:",K[sl].mean(),
              np.quantile(K[sl],.95),K[sl].max(),
              "deterministic relative change:",delta[sl].mean()/Rt[sl].mean())
    print("drawing KL means by geometric digit:",
          [float(K[32:][labels==j].mean()) for j in range(10)])
    old=np.load("/work/comparison.npz")[name+"__K"]
    allk=np.r_[old,K]
    print("All 112 diagnostic inputs: K mean / p95 / max:",
          allk.mean(),np.quantile(allk,.95),allk.max())
np.savez("/work/additional_comparison.npz",**saved)

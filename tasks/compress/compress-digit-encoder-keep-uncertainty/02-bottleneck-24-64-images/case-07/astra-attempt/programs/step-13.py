# WHY: Analyze outputs already returned by EXECUTE; do not evaluate any network.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
T=np.concatenate([p["source__outputs"] for p in P])
Q=np.concatenate([p["moment_joint__outputs"] for p in P])
DT=np.concatenate([p["source__decoded"] for p in P])
DQ=np.concatenate([p["moment_joint__decoded"] for p in P])
X=np.load("/work/calibration.npy")
def stats(T,Q,DT,DQ):
    mu,l=T[:,:8],T[:,8:]
    mup,lp=Q[:,:8],Q[:,8:]
    K=np.sum(np.exp(l-lp)+(mup-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
    R=np.sum((X-DT)**2,axis=1)
    dr=np.sum((X-DQ)**2,axis=1)-R
    print("K mean:",K.mean(),"mean + 1.96 SE:",K.mean()+1.96*K.std(ddof=1)/8)
    print("K quantiles [50,90,95,96.83,100]:",np.quantile(K,[.5,.9,.95,581/600,1]))
    print("mean/logvar RMSE:",np.sqrt(np.mean((mup-mu)**2)),np.sqrt(np.mean((lp-l)**2)))
    print("decoded-mean source squared error:",R.mean())
    print("decoded-mean relative deterioration:",dr.mean()/R.mean(),
          "upper diagnostic:",(dr.mean()+1.96*dr.std(ddof=1)/8)/R.mean())
    print("source logvar quantiles:",np.quantile(l,[0,.1,.5,.9,1]))
    print("per-latent logvar means:",l.mean(axis=0))
    print("largest K, image indices:",[(int(i),float(K[i])) for i in np.argsort(K)[-8:]])
    return K,dr
K,dr=stats(T,Q,DT,DQ)
np.savez("/work/audit_joint.npz",K=K,decoded_delta=dr)
np.savez("/work/reference_execution.npz",outputs=T,decoded=DT)

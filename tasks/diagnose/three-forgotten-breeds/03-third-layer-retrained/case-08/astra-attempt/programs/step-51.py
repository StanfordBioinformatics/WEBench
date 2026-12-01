# WHY: Measure geometric effect sizes and residual magnitudes using parameter arrays only.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz"); G=np.load("/work/weight_diagnostics.npz")
K={i:W[f"conv{i}_w"].sum((2,3)) for i in range(1,7)};K[4]=G["K4"]
D={6:G["F"],5:G["F"]@K[6],4:G["F"]@K[6]@K[5]}
D[3]=D[4]@(np.eye(96)+.5*K[4])
rng=np.random.default_rng(2075)
for i in [3,4,5,6]:
    rn=np.linalg.norm(W[f"conv{i}_w"].reshape(len(W[f"conv{i}_b"]),-1),axis=1)
    M=K[i]/rn[:,None];b=W[f"conv{i}_b"]/rn
    prior=.4 if i in [3,6] else .65
    n=M.shape[1]
    v=lsq_linear(np.vstack([M,.1*np.eye(n)]),np.r_[-b,np.full(n,.1*prior)],bounds=(0,3)).x
    r=b+M@v
    T=D[i].T
    U,S,V=np.linalg.svd(T,full_matrices=False)
    rank=(S>S[0]*1e-8).sum()
    frac=np.linalg.norm(U[:,:rank].T@r)**2/np.linalg.norm(r)**2
    print("layer",i,"residual norm",round(np.linalg.norm(r),3),"RMS",round(np.sqrt(np.mean(r*r)),3),
          "class subspace fraction",round(frac,3),"dimension",rank,"of",len(r))
    if i==3:
        dn=D[i]/np.linalg.norm(D[i],axis=1,keepdims=True)
        obs=dn@r
        null=np.array([dn@rng.permutation(r) for _ in range(4000)])
        z=(obs-null.mean(0))/null.std(0)
        print("class residual projections",np.round(obs,3))
        print("permutation standardized effects",np.round(z,2))
        print("row residual extremes",[(int(k),round(float(r[k]),3)) for k in np.argsort(np.abs(r))[-15:][::-1]])
        print("class-direction correlations")
        corr=dn@dn.T
        for j in [10,11,12,13,15]:
            print(j,[(int(k),round(float(corr[j,k]),2)) for k in np.argsort(-corr[j])[:7]])

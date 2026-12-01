# WHY: Compare edit directions with weight-derived class feature associations and inspect coefficient distributions.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=200)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    q=F[c]; qc=q-F.mean(0)
    features=np.stack([np.maximum(q,0),np.maximum(qc,0),np.exp(10*q),np.exp(20*q),np.maximum(q-q.max()+.1,0)],axis=1)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        print("row",r, "projections (+raw,+center,exp10,exp20,top)",d@features)
        for t in [-.05,0,.025,.05,.1]:
            ix=q>t
            print(" Fc >",t,"n",ix.sum(),"dmean",d[ix].mean(),"dnorm",np.linalg.norm(d[ix]),"min,max",np.min(d[ix]),np.max(d[ix]))
        print("quantiles abs",np.quantile(np.abs(d),[0,.1,.25,.5,.75,.9,1]))
    # Print all coefficients for edits that affect only their target row.
    if np.count_nonzero(np.linalg.norm(D,axis=1)>1e-10)==1:
        ix=np.argsort(q)[::-1]
        print("descending target association: index, F_c, edit")
        print(np.c_[ix,q[ix],D[c,ix]])

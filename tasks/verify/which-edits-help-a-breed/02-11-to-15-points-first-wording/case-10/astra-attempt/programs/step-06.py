# WHY: Inspect sparse edit components together with their associated head weights and classify exact antisymmetric components.
import numpy as np
F=np.asarray(W["fc1_w"]); A=np.asarray(W["fc2_w"]); Ac=A-A.mean(axis=0)
targets=[14,11,2,13,1,3,17,16,12,19]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    inds=np.flatnonzero(abs(d)>.004)
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"TARGET",c)
    print("index, target delta, fc2 centered target weight, fc1 row sum, fc1 bias")
    print(np.stack([inds,d[inds],Ac[c,inds],F.sum(axis=1)[inds],np.asarray(W["fc1_b"])[inds]],axis=1))
    if len(nz)==2:
        k=next(k for k in nz if k!=c)
        exact=(np.abs(d+D[k])<1e-12)&(abs(d)>.004)
        print("exact opposite support",np.flatnonzero(exact),"target signs",np.unique(np.sign(d[exact])))

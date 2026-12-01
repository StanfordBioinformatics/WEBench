# WHY: Factor downstream weight directions through layer matrices, with nonnegative coefficients.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
mats=[("fc1",w["fc1_w"])]
for i in [6,5,4,3,2]:
    a=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        b=np.eye(96)
        for g in range(4): b[24*g:24*g+24,24*g:24*g+24]+=a[24*g:24*g+24]
        a=b
    mats.append((str(i),a))
c=w["conv1_w"];dc=c.sum((2,3))
detail=np.sqrt(((c-c.mean((2,3),keepdims=True))**2).sum((1,2,3)))
desc=np.stack([dc.sum(1)/3, dc@np.array([.5,0,-.5]),dc@np.array([-.5,1,-.5]),detail],axis=1)
out={}
for reg in [.01,.1,1.,10.]:
    for rownorm in [False,True]:
        d=np.maximum(w["fc2_w"]-w["fc2_w"].mean(0),0).T
        for name,a in mats:
            if rownorm:a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-10)
            lam=reg*np.mean(a*a)*a.shape[0]
            aug=np.vstack([a,np.sqrt(lam)*np.eye(a.shape[1])])
            ds=[]
            for u in range(12):
                rhs=np.r_[d[:,u],np.zeros(a.shape[1])]
                ds.append(nnls(aug,rhs,maxiter=5000)[0])
            d=np.array(ds).T
            d/=np.linalg.norm(d,axis=0,keepdims=True)+1e-10
        d=d.T
        out[f"{reg}_{rownorm}"]=d
        d-=d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-10
        print("\nreg",reg,"rownorm",rownorm,"\n",d@desc)
        print("top filters\n",np.argsort(d,axis=1)[:,-5:][:,::-1])
np.savez("/work/factor_directions.npz",**out)

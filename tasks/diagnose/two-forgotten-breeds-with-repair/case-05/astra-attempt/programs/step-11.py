# WHY: Correct folded-bias weight relations for convolution padding, using only architecture geometry and weights.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load("/work/original.npz")
pad=np.array([5,6,7,8,7,6,5],dtype=float)/8
S5=np.einsum("oik,k->oi",z["conv5_w"][:,:,0,:],pad)
V6=np.einsum("oik,k->oi",z["conv6_w"][:,:,:,0],pad)
H=z["fc2_w"]-z["fc2_w"].mean(axis=0); F=z["fc1_w"]
D=H@F; E=D@V6
for k,w in [(5,S5),(6,V6)]:
    b=z[f"conv{k}_b"]; t=w.sum(axis=1)
    fit=np.linalg.lstsq(np.stack([np.ones(128),-t],axis=1),b,rcond=None)[0]
    r=b-fit[0]+fit[1]*t
    print("conv",k,"padding fit",np.round(fit,4),"correlation",np.corrcoef(b,t)[0,1],"residstd",r.std())
    d=E if k==5 else D
    print("class projections",np.round(d@r/np.linalg.norm(d,axis=1),3))
    # Symmetric and free per-tap coefficient fits, also strictly tensor regressions.
    raw=z[f"conv{k}_w"].reshape(128,z[f"conv{k}_w"].shape[1],7).sum(axis=1)
    sym=np.stack([raw[:,3],raw[:,2]+raw[:,4],raw[:,1]+raw[:,5],raw[:,0]+raw[:,6]],axis=1)
    for label,a in [("symmetric",sym),("free",raw)]:
        A=np.column_stack([np.ones(128),-a])
        p=np.linalg.lstsq(A,b,rcond=None)[0]
        rr=b-A@p
        print(label,"coefficients",np.round(p,3),"residstd",rr.std(),
              "projections",np.round(d@rr/np.linalg.norm(d,axis=1),3))
b=z["conv5_b"]; t=S5.sum(axis=1)
for dname,d in [("linear",E),("positive",np.maximum(E,0))]:
    d=d-d.mean(axis=1,keepdims=True); d/=np.linalg.norm(d,axis=1,keepdims=True)
    arr=[]
    for pair in combinations(range(12),2):
        A=np.column_stack([np.ones(128),-t,-d[pair[0]],-d[pair[1]]])
        fit=lsq_linear(A,b,bounds=([-np.inf,.25,0,0],[np.inf,1.2,np.inf,np.inf]))
        arr.append((float(np.linalg.norm(A@fit.x-b)),pair,fit.x))
    print("pair fits",dname)
    for err,p,x in sorted(arr,key=lambda a:a[0])[:10]: print(p,round(err,4),np.round(x,4))
np.savez("/work/padding_contractions.npz",S5=S5,V6=V6,E=E,pad=pad)

# WHY: Derive upstream scale proxies from conv1 weight quadratic forms and the stated batch-normalization mechanism, without evaluating any input or activation.
import numpy as np
from scipy.optimize import nnls
W=np.load("/work/weights.npz"); paths=np.load("/work/paths.npz")
C1=W["conv1_w"].reshape(32,-1)
C2=W["conv2_w"]; S2=C2.sum(axis=(2,3))
coords=np.array([(y,x) for y in range(3) for x in range(5)])
d2=np.sum((coords[:,None,:]-coords[None,:,:])**2,axis=-1)
color_dirs=[np.ones(3),np.array([1,0,0]),np.array([0,1,0]),np.array([0,0,1])]
bases=[]; descriptions=[]
for ell in [0,.5,1,2,4,8,16]:
    spatial=np.eye(15) if ell==0 else np.exp(-d2/(2*ell*ell))
    for c in color_dirs:
        bases.append(np.kron(np.outer(c,c),spatial))
        descriptions.append((ell,tuple(c)))
Q=np.array([np.einsum("oi,ij,oj->o",C1,B,C1) for B in bases]).T
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for reg in [.001,.01,.1,1]:
    a,_=nnls(np.vstack([Q,np.sqrt(reg)*np.eye(len(bases))]),
             np.r_[np.ones(32),np.zeros(len(bases))])
    v=np.sqrt(Q@a)
    v/=v.mean()
    print("\nregularization",reg,"relative filter scales",v)
    print("Largest covariance basis coefficients",
          [(descriptions[i],round(a[i],3)) for i in np.argsort(-a)[:6]])
    d=np.maximum(paths["backcenter"],0)
    d/=d.sum(axis=1,keepdims=True)
    for bf in [0,1,2,4]:
        inh=-(S2@v+bf*W["conv2_b"])/np.linalg.norm(S2,axis=1)
        score=d@((inh-inh.mean())/inh.std())
        print("biasfactor",bf,"scores",score,"top",np.argsort(-score)[:6])

# WHY: Factor output weight directions through lower-layer weight dictionaries
# using nonnegative regularised least squares, without fitting network behavior.
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import block_diag
D=np.load("/work/weights_copy.npz")
A=[D[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)]
A[3]=np.eye(96)+block_diag(*[A[3][i*24:(i+1)*24] for i in range(4)])
M=[D["fc1_w"],A[5],A[4],A[3],A[2],A[1]]
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
C=D["conv1_w"].sum(axis=(2,3))
R={}
for lam in [.01,.1,1.,10.]:
    x=np.maximum(F,0)
    for a in M:
        a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
        aa=np.vstack([a,np.sqrt(lam)*np.eye(a.shape[1])])
        xx=[]
        for r in x:
            t=np.r_[r,np.zeros(a.shape[1])]
            xx.append(nnls(aa,t,maxiter=2000)[0])
        x=np.array(xx)
        x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    R[str(lam)]=x
    y=x-x.mean(axis=0)
    y/=np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-9)
    print("lambda",lam)
    print("RGB",np.round(y@C,3))
    print("top raw channels",np.argsort(x,axis=1)[:,-6:])
    print("top centred channels",np.argsort(y,axis=1)[:,-4:])
np.savez("/work/nnls_directions.npz",**R)

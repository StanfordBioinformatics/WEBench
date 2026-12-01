# WHY: Inspect whether the parameter discrepancy is predominantly a spatially shared low-rank change.
import numpy as np
from scipy.linalg import eigh
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz"); R=np.load("/work/fault_direction.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
b=Z["conv5_b"]; r=R["r"]; r=r/np.linalg.norm(r)
means=A.mean(1); base=np.column_stack([np.ones(128),b])
E=means-base@np.linalg.lstsq(base,means,rcond=None)[0]
print("spatial row-mean residual singular values",np.linalg.svd(E,compute_uv=False))
print("residual spatial correlations\n",np.corrcoef(E.T))
print("r projection per spatial position",r@E)
print("conv5 spatial-mean component norm",np.linalg.norm(A.mean(2))*np.sqrt(7),
      "spatially varying component norm",np.linalg.norm(A-A.mean(2,keepdims=True)))
print("r projections per input channel statistics",np.quantile(r@A.mean(2),[0,.1,.25,.5,.75,.9,1]))
G5=np.einsum("ois,pis->op",A,A); G6=np.einsum("ois,ojs->ij",B,B)
s5=np.sqrt(np.diag(G5)); s6=np.sqrt(np.diag(G6))
X=G5/np.outer(s5,s5); Y=G6/np.outer(s6,s6)
e,V=eigh(X,Y+.25*np.eye(128))
print("generalized eig spectrum",np.r_[e[:10],e[-10:]])
P=D["D5"]*s5[None,:]; P/=np.linalg.norm(P,axis=1,keepdims=True)
print("class energy in generalized high/low modes")
for n in [1,2,4,8,16,32]:
    for side,v in [("low",V[:,:n]),("high",V[:,-n:])]:
        q=np.linalg.qr(v)[0]
        print(n,side,np.round(np.linalg.norm(P@q,axis=1)**2,3))
print("r overlap generalized extremes")
rr=r/s5; rr/=np.linalg.norm(rr)
for n in [1,2,4,8,16,32]:
    print(n, float(np.linalg.norm(rr@np.linalg.qr(V[:,:n])[0])**2),
          float(np.linalg.norm(rr@np.linalg.qr(V[:,-n:])[0])**2))

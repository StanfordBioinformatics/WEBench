# WHY: Construct a positive-semidefinite weight-space metric by matching folded filter norms.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
O=np.load("/work/weight_offsets.npz")
m=np.load("/work/rgb_offset.npy")
w=S["conv1_w"]; A=w.reshape(32,-1)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d2=((coords[:,None]-coords[None,:])**2).sum(-1)
directions=np.array([[1,1,1],[1,-1,0],[1,1,-2],[1,0,0],[0,1,0],[0,0,1]],float)
directions/=np.linalg.norm(directions,axis=1,keepdims=True)
lengths=np.array([0.,.65,1.4,3.,7.,20.])
bases=[]; desc=[]; cols=[]
for li,l in enumerate(lengths):
    R=np.eye(15) if l==0 else np.exp(-d2/(2*l*l))
    for ci,c in enumerate(directions):
        K=np.kron(np.outer(c,c),R)
        bases.append(K); desc.append((li,ci))
        cols.append(np.einsum("oi,ij,oj->o",A,K,A))
T=np.array(cols).T
# The small residual first-layer bias is retained as a weight-only centering correction.
beta=S["conv1_b"]+w.sum((2,3))@m
scale=np.sqrt(2*np.pi)*np.maximum(O["offset1"]-.5*beta,.08)
target=scale**2
# A smooth low-frequency prior; ridge stabilizes this underdetermined tensor equation.
prior=np.zeros(len(bases))
for k,(li,ci) in enumerate(desc):
    spatial=[.02,.03,.08,.17,.3,.4][li]
    prior[k]=spatial*([2.5,.12,.15,.08,.08,.08][ci])
rel=T/np.maximum(target[:,None],.1)
rhs=np.ones(32)
ridge=.06
fit=lsq_linear(np.vstack([rel,np.sqrt(ridge)*np.eye(len(bases))]),
               np.r_[rhs,np.sqrt(ridge)*prior],bounds=(0,np.inf),tol=1e-11).x
C=sum(a*b for a,b in zip(fit,bases))
print("Relative squared-norm equation residual:",np.linalg.norm(T@fit-target)/np.linalg.norm(target))
print("Metric coefficients (length x color direction):\n",fit.reshape(len(lengths),-1))
C0=sum(fit[k]*np.outer(directions[ci],directions[ci]) for k,(li,ci) in enumerate(desc))
print("Zero-lag RGB metric:\n",C0)
print("Folded scales vs metric norms:\n",np.c_[scale,np.sqrt(np.diag(A@C@A.T))])
np.savez("/work/photo_metric.npz",coef=fit.reshape(len(lengths),-1),
         lengths=lengths,directions=directions,rgb_mean=m,scale1=scale)

# WHY: Build a weight-only hierarchical repair with quantile-restored, mildly denoised fine scores and an analytic unaffected-prediction preservation property.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
C=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
un=np.array([0,1,4,7])
groups=[(3,np.array([2,3,8,10])),(6,np.array([5,6,9,11]))]

# Restore affected rows to a common empirical weight-distribution reference.
reference=np.sort(B[un],axis=1).mean(axis=0)
Q=B.copy()
for _,ids in groups:
    for j in ids:
        order=np.argsort(B[j],kind="stable")
        Q[j,order]=reference
qb=b+(Q-B).mean(axis=1)

# A rank-11 signal subspace derived solely from adjacent weight tensors.
J=np.eye(128)-np.ones((128,128))/128
K=J@A@C@C.T@A.T@J
e,L=np.linalg.eigh((K+K.T)/2)
L=L[:,-11:]
P=L@L.T

refD=B[un]-B[un].mean(axis=0)
refD-=refD.mean(axis=1,keepdims=True)
r_ref=np.linalg.norm(refD@P)**2/np.linalg.norm(refD)**2

F=Q.copy()
stats=[]
for target,ids in groups:
    common=Q[ids].mean(axis=0)
    D=Q[ids]-common
    rowmeans=D.mean(axis=1,keepdims=True)
    D0=D-rowmeans
    S=D0@P
    N=D0-S
    r=np.linalg.norm(S)**2/np.linalg.norm(D0)**2
    rho=min(1.0,np.sqrt(r*(1-r_ref)/(r_ref*(1-r))))
    smooth=S+rho*N
    scale=np.linalg.norm(D0)/np.linalg.norm(smooth)
    F[ids]=common+rowmeans+scale*smooth
    stats.append((target,float(r),float(rho),float(scale)))

epsilon=2.0**-12
newB=B.copy()
newb=b.copy()
for target,ids in groups:
    fine=np.c_[F[ids],qb[ids]]
    # This common affine subtraction leaves within-group rankings unchanged.
    fine-=fine.max(axis=0,keepdims=True)+1e-8
    repaired=np.r_[B[target],b[target]][None,:]+epsilon*fine
    newB[ids]=repaired[:,:128]
    newb[ids]=repaired[:,128]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.c_[newB-B,newb-b].astype(np.float64)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_design.npz",quantile=Q,fine=F,fine_bias=qb,
         signal_basis=L,reference_coherence=r_ref,epsilon=epsilon)

actual=np.c_[B,b]+U2@V2
original=np.c_[B,b]
print("reference coherence:",r_ref)
print("group target, original coherence, residual multiplier, rescale:",stats)
print("fc1 change norm:",np.linalg.norm(U1@V1))
print("unaffected coefficient change:",np.max(np.abs(actual[un]-original[un])))
for target,ids in groups:
    print("group",ids.tolist(),"maximum coefficient increase over source target:",
          np.max(actual[ids]-original[target]))
print("factor shapes:",U1.shape,V1.shape,U2.shape,V2.shape)
print("factor maximum magnitude:",max(np.max(np.abs(x)) for x in [U1,V1,U2,V2]))
print("saved /work/answer.npz")

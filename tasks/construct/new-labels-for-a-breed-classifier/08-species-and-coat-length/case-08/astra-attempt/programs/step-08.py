# WHY: Write the target head by a fixed nested weight-space projection and cardinality-prior transformation.
import numpy as np
from pathlib import Path
d=np.load('/work/head_inspection.npz')
F,b,A,a=[d[k] for k in ('F','b','A','a')]
groups=[[4,5],[0,1,2,3],[10,11,12,13,14,16,17,19],[6,7,8,9,15,18]]
n=np.array([len(g) for g in groups],dtype=float)
J=np.zeros((4,20),dtype=float)
for k,g in enumerate(groups): J[k,g]=1/n[k]
C=np.zeros((3,20),dtype=float)
C[0,:6]=1/6
C[0,6:]=-1/14
C[1]=J[0]-J[1]
C[2]=J[2]-J[3]
T=C.copy()
ridges=[]
for k,inds in [(1,np.arange(6)),(2,np.arange(6,20))]:
    # Rows of R encode within-target-group differences of supplied breed weights.
    R=np.eye(20)[inds].copy()
    for r,i in enumerate(inds):
        group=next(j for j,g in enumerate(groups) if i in g)
        R[r]-=J[group]
    D=R@F
    sv=np.linalg.svd(D,compute_uv=False)
    rank=int(np.sum(sv>1e-10))
    lam=float(np.sum(D*D)/rank)
    q=C[k]@F
    beta=np.linalg.solve(D@D.T+lam*np.eye(len(inds)),D@q)
    t=C[k]-beta@R
    # Preserve contrast strength while reducing nuisance overlap.
    t*=np.linalg.norm(q)/np.linalg.norm(t@F)
    T[k]=t
    ridges.append(lam)
# Exact recomposition of species and conditional-coat contrasts,
# with the source-wide common affine score omitted.
H=np.array([[.7, 2/3, 0],
            [.7,-1/3, 0],
            [-.3,0,3/7],
            [-.3,0,-4/7]],dtype=float)
V=H@T@F
c=H@T@b+np.log(n)
# Remove a common target logit; this has no effect on argmax.
V-=V.mean(axis=0,keepdims=True)
c-=c.mean()
V=np.asarray(V,dtype=np.float64)
c=np.asarray(c,dtype=np.float64)
assert V.shape==(4,128) and c.shape==(4,)
assert np.isfinite(V).all() and np.isfinite(c).all()
assert max(np.max(np.abs(V)),np.max(np.abs(c)))<=1e6
np.savez('/work/answer.npz',new_fc2_w=V,new_fc2_b=c)
np.savez('/work/final_construction.npz',T=T,H=H,counts=n,ridges=np.array(ridges))
Q=C@F
Qnew=T@F
print("Written /work/answer.npz")
print("Ridge strengths (cat coat, dog coat):",ridges)
print("Contrast norms, original/new:")
print(np.column_stack([np.linalg.norm(Q,axis=1),np.linalg.norm(Qnew,axis=1)]))
print("Contrast cosines:",
      np.sum(Q*Qnew,axis=1)/np.linalg.norm(Q,axis=1)/np.linalg.norm(Qnew,axis=1))
print("Cat/dog coat cosine, original/new:",
      np.dot(Q[1],Q[2])/np.linalg.norm(Q[1])/np.linalg.norm(Q[2]),
      np.dot(Qnew[1],Qnew[2])/np.linalg.norm(Qnew[1])/np.linalg.norm(Qnew[2]))
print("Target row norms:",np.linalg.norm(V,axis=1))
print("Target biases:",c)
print("Max absolute entries:",np.max(np.abs(V)),np.max(np.abs(c)))
print("File size:",Path('/work/answer.npz').stat().st_size)

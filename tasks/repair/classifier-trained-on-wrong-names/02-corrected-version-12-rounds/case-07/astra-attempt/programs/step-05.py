# WHY: Decompose the dominant fault contrast using only head-weight subspaces.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
D=np.array([0,2,3,4,5,6,7,9,10]); T=np.array([1,8,11])
groups=[[0,1,5,6],[4,7,8,10],[2,3,9,11]]
v=B[T].mean(0)-B[D].mean(0)
C=B.copy(); C[D]+=v; C-=C.mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
P=np.zeros((12,12))
for g in groups: P[np.ix_(g,g)]=1/4
G=P-np.ones((12,12))/12; H=np.eye(12)-P
e=np.ones(128)/np.sqrt(128)
A0=A-np.outer(A@e,e)
U,s,V=np.linalg.svd(A0,full_matrices=False)
print("A without uniform input singular values first16",s[:16])
print("status projections first16",U[:,:16].T@v)
m=A@e; m/=np.linalg.norm(m)
Un,sn,Vn=np.linalg.svd(A-np.outer(m,m@A),full_matrices=False)
print("A without uniform output image singular values",sn[:16])
print("status projections",Un[:,:16].T@v)
print("status magnitude",np.linalg.norm(v),"component along A uniform",m@v)
Q=np.linalg.svd(G@C,full_matrices=False)[2][:2].T
print("v projection on coarse B basis",Q.T@v)
AA=A@A.T
Z=G@C
for g,j in zip(groups,T):
 k=[i for i in g if i!=j]
 d=C[j]-C[k].mean(0); mg=C[k].mean(0)
 print(g, "d A norm",np.linalg.norm(d@A),"coarse-d scalar",d@AA@mg/(mg@AA@mg),"norm d",np.linalg.norm(d))
print("status removed vs preserved subspace norms")
for k in [4,6,8,10,12,16,24]:
 R=Un[:,:k]
 vh=R@(R.T@v)
 print(k,np.linalg.norm(vh),np.linalg.norm(vh@A),np.mean(vh),np.linalg.norm(v-vh),np.mean(v-vh<0))
# Describe a nonnegative bias-only estimate by a column-weight simplex projection.
from scipy.optimize import brentq
c=brentq(lambda c:np.maximum(v-c,0).sum()-v.sum(),v.min()-1,v.max()+1)
d=np.maximum(v-c,0)
print("positive shift with preserved total mean: clipping threshold",c,"fault norm",np.linalg.norm(d),"residual norm",np.linalg.norm(v-d))
print("residual relative alignment with class/coarse bases",np.linalg.norm(Q.T@(v-d)),np.linalg.norm(Un[:,:8].T@(v-d)))

# WHY: Measure head/backbone spectral balance in label-group weight directions, without running images.
import numpy as np
from scipy.linalg import eigh
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
bad=np.array([0,1,2,3,4,5,7,8,9]); good=np.array([6,10,11])
groups=[[0,3,7,6],[4,8,9,10],[1,2,5,11]]
t=B[good].mean(0)
Ap=A-.32*np.outer(t,np.ones(128))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
Uk,sk,_=np.linalg.svd(K,full_matrices=False)
Q=Uk[:,:8]
F=Q.T@Ap.T@Ap@Q
G=np.diag(sk[:8]**2)
ev,evc=eigh(F,G)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("generalized head/backbone eigenvalues:",ev)
print("K-basis A squared column norm / K singular^2:",np.diag(F)/np.diag(G))
H=Ap@Q
U,s,V=np.linalg.svd(H,full_matrices=False)
drift=t-B[bad].mean(0)
ds=U@(U.T@drift)
C=B.copy(); C[bad]+=drift-ds
C-=C.mean(0)
print("backbone-aligned drift norm:",np.linalg.norm(ds),"mean:",ds.mean())
print("backbone-aligned shared correction norm:",np.linalg.norm(drift-ds))
print("corrected B row norms:",np.linalg.norm(C,axis=1))
print("corrected B row means:",C.mean(1))
print("corrected B Ap row means:",(C@Ap).mean(1))
means=np.array([C[g].mean(0) for g in groups])
means-=means.mean(0)
J=means@Ap
Uj,sj,Vj=np.linalg.svd(J,full_matrices=False)
Gdir=Vj[:2].T
print("group direction overlaps with 8-D backbone space",np.linalg.svd(Q.T@Gdir,compute_uv=False))
for j in range(2):
    q=Gdir[:,j]
    print("group",j,"head energy",np.linalg.norm(Ap@q)**2,"backbone energy",np.linalg.norm(K.T@q)**2)
print("row norms of class contrasts and their fc1 products:")
for g in groups:
    E=C[g]-C[g].mean(0)
    print(g,np.linalg.norm(E,axis=1),np.linalg.norm(E@Ap,axis=1),
          "product means",(E@Ap).mean(1))
print("within-group target-vs-bad correlations")
for g in groups:
    g=np.array(g)
    E=C[g]
    gram=(E@Ap)@(E@Ap).T
    print(g,gram)
np.savez("/work/backbone_aligned_components.npz",Ap=Ap,Q=Q,U=U,s=s,ds=ds,C=C,ev=ev)

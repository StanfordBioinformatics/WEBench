# WHY: Measure common-mode and cross-layer spectral residuals using weight matrices, not feature samples.
import numpy as np
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"])
C=np.array(W["conv6_w"]).reshape(128,-1)
e,q=np.linalg.eigh(C@C.T); q=q[:,::-1]; e=e[::-1]
o=np.ones(128)/np.sqrt(128)
print("ones alignment conv6",np.round(q[:,:20].T@o,3))
print("A common direction norm",np.linalg.norm(A@o))
print("C common direction norm",np.linalg.norm(C.T@o))
print("common direction versus A input eigenvectors")
u,s,v=np.linalg.svd(A,full_matrices=False)
print(np.round(v[:20]@o,3))
for d in [6,8,11,16,24,40]:
 P=q[:,:d]@q[:,:d].T
 E=A@(np.eye(128)-P)
 ue,se,ve=np.linalg.svd(E,full_matrices=False)
 v0=(np.eye(128)-P)@o
 v0/=np.linalg.norm(v0)
 print("d",d,"residual eig top",np.round(se[:8],3),
       "first residual right cos ones",np.round(ve[:8]@o,3),
       "A residual common norm",round(np.linalg.norm(A@v0),3))
 print("mean row main/residual: ranges",np.round([np.min((A@P).mean(1)),np.max((A@P).mean(1)),np.std((A@P).mean(1)),np.min(E.mean(1)),np.max(E.mean(1)),np.std(E.mean(1))],4))
 print("B*A v0",np.round(B@A@v0,3))
 print("v0 cos original",np.dot(v0,o))
# Check correlation after removing isotropic noise from adjacent Grams.
GA=A.T@A; GC=C@C.T
idx=~np.eye(128,dtype=bool)
k=np.sum(GA[idx]*GC[idx])/np.sum(GC[idx]**2)
E=GA-k*GC
ee,qq=np.linalg.eigh(E); order=np.argsort(np.abs(ee))[::-1]
print("Gram scaling",k,"residual eigenvalues",np.round(ee[order[:20]],3))
print("residual top eig ones cosine",np.round(qq[:,order[:20]].T@o,3))
print("Gram fit relative offdiag residual",np.linalg.norm(E[idx])/np.linalg.norm(GA[idx]))

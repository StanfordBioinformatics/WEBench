# WHY: Analyze affine transformations of the supplied head and weight-only bias geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
groups=[[1,4,5,6],[0,2,3,7],[13,14,16,18],[8,9,10,11,12,15,17,19]]
L=np.zeros((4,20)); H=np.zeros((20,4))
for k,g in enumerate(groups):
    L[k,g]=1/len(g); H[g,k]=1
P=np.eye(20)-np.ones((20,20))/20
E=np.eye(20)-H@L
Ac=P@A; bc=P@b
M=L@Ac; D=E@A
lam=np.sum(D*D)/np.linalg.matrix_rank(D)
T=L@P-M@D.T@np.linalg.solve(D@D.T+lam*np.eye(20),E)
V=T@A; vb=T@b
print("lambda",lam)
print("mixing matrix",T)
print("new bias",vb)
print("row sums",V.sum(1))
print("row norms",np.linalg.norm(V,axis=1))
print("breed-weight alignments", V@Ac.T)
print("target-centroid alignments", V@M.T)
X=np.stack([np.ones(20),Ac.sum(1),np.sum(Ac**2,axis=1)],axis=1)
q=np.linalg.lstsq(X,b,rcond=None)[0]
print("bias relation [constant, row_sum, squared_norm]",q)
print("relative bias residual",np.linalg.norm(X@q-b)/np.linalg.norm(b-b.mean()))
F=np.asarray(W["fc1_w"])
K=F@F.T
K/=np.trace(K)/128
print("incoming-metric group spread",[np.trace(D[g]@K@D[g].T)/len(g) for g in groups])
print("incoming-metric total spread",np.trace(D@K@D.T))

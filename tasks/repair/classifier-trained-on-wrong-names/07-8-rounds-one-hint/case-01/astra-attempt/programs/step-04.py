# WHY: Measure label-collapse directions and cross-layer weight alignment.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); A=A-A.mean(1,keepdims=True)
B=np.asarray(W["fc2_w"]); B=B-B.mean(1,keepdims=True)
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
D=np.zeros((3,12))
G=np.zeros((3,12))
for k,g in enumerate(groups):
    D[k,g[:3]]=-1/3
    D[k,g[-1]]=1
    G[k,g]=1/4
C=D@B
print("Recipient-minus-source contrast Gram:\n",C@C.T)
print("Contrast norms:",np.linalg.norm(C,axis=1))
print("Common contrast norm:",np.linalg.norm(C.mean(0)))
print("Contrast Gram through fc1 centered weights:\n",(C@A)@(C@A).T)
print("Common contrast through fc1 norm:",np.linalg.norm(C.mean(0)@A))
print("Group-mean Gram:\n",(G@B)@(G@B).T)
print("Common contrast vs fc1 row means correlation:",np.corrcoef(C.mean(0),W["fc1_w"].mean(1))[0,1])
Q=np.eye(12)
for g in groups:
    Q[np.ix_(g,g)]-=1/4
BB=Q@B
ev,vec=np.linalg.eigh(BB@BB.T)
print("Within-group contrast eigenvalues:",ev)
p=D.mean(0); p=p/np.linalg.norm(p)
print("Normalized pooled recipient contrast energy:",np.linalg.norm(p@B)**2)
print("Remaining within-group average contrast energy:",(np.linalg.norm(BB)**2-np.linalg.norm(p@B)**2)/8)
print("Pooled contrast alignment with within-group top eigenvectors:",vec[:,-5:].T@p)
print("Within-group source differences:")
for g in groups:
    print(g,[(i,j,float(np.linalg.norm(B[i]-B[j]))) for ii,i in enumerate(g[:3]) for j in g[:3][ii+1:]])
u,s,v=np.linalg.svd(A,full_matrices=False)
m=np.asarray(W["fc1_w"]).mean(1)
print("fc1 row mean energy:",np.linalg.norm(m)**2)
print("fc1 row mean projections on first 16 left singular vectors:",u[:,:16].T@m)
print("Pooled contrast projections on first 16 fc1 left singular vectors:",u[:,:16].T@C.mean(0))
print("fc1 centered Frobenius squared:",np.linalg.norm(A)**2)

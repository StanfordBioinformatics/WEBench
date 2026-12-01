# WHY: Estimate the size of the known corruption direction using unaffected label contrasts and head weight geometry, not network behavior.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
keep=[0,2,5]
C=[]
for g in groups:
    c=np.zeros(12); c[g[1]]=1/np.sqrt(2); c[g[2]]=-1/np.sqrt(2); C.append(c)
    c=np.zeros(12); c[g[1]]=1/np.sqrt(6); c[g[2]]=1/np.sqrt(6); c[g[3]]=-2/np.sqrt(6); C.append(c)
C=np.array(C)
d=np.full(12,-.25); d[keep]=.75
u=d/np.linalg.norm(d)
Bc=B-B.mean(1,keepdims=True)
r=u@Bc; contrasts=C@Bc
Ac=A-A.mean(1,keepdims=True)
L,s,R=np.linalg.svd(Ac,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("Preserved six contrast squared norms",np.sum(contrasts**2,axis=1))
print("Their average squared norm",np.mean(np.sum(contrasts**2,axis=1)))
print("Corruption-direction squared norm",r@r)
print("Norm-matching retention",np.sqrt(np.mean(np.sum(contrasts**2,axis=1))/(r@r)))
print("Variance-ratio retention",np.mean(np.sum(contrasts**2,axis=1))/(r@r))
for lo,hi in [(0,3),(3,6),(6,9),(9,12),(12,20),(20,40),(40,128)]:
    print("fc1 spectral band",lo,hi,
          "contrast average energy",np.mean(np.sum((contrasts@L[:,lo:hi])**2,axis=1)),
          "corruption direction energy",np.sum((r@L[:,lo:hi])**2))
for retention in [1., .75, .5, .25, 0.]:
    X=Bc-(1-retention)*np.outer(u,r)
    print("retention",retention,"row stds",X.std(1),"total squared norm",np.sum(X*X))
print("fc1 mean residual after projections onto centered fc1 learned left singular space:")
m=A.mean(1)
for k in [3,6,9,12,20,40]:
    print(k, np.linalg.norm(L[:,:k].T@m)**2/np.linalg.norm(m)**2)
print("fc1 row std vs outgoing within-group contrast norm corr:",
      np.corrcoef(A.std(1),np.linalg.norm(C@B,axis=0))[0,1])
print("Small fc1 std rows and outgoing weights:")
for j in np.argsort(A.std(1))[:12]:
    print(j, A[j].mean(),A[j].std(),B[:,j])

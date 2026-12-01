# WHY: Examine canonical coefficients and hyperplane relationships to identify provable dead units and possible cancellations.
import numpy as np
from scipy.spatial.distance import pdist, squareform
z=np.load('/work/source_weights.npz'); c=np.load('/work/canonical.npz'); b=np.load('/work/relaxation.npz')
R,C,D=c['R'],c['C'],c['D']
for j in [22,9,131,18,103,71,54,66,78,57,55,191,109,119]:
    print("row",j,"C +,-,0",np.sum(C[j]>0),np.sum(C[j]<0),np.sum(C[j]==0),
          "C range",C[j].min(),C[j].max(),"D",D[j])
    print("C",C[j])
print("first forms R")
for k,r in enumerate(R): print(k,np.where(c['gid']==k)[0].tolist(),r)
print("near same direction different bias")
V=R[:,:12]; V=V/np.linalg.norm(V,axis=1)[:,None]
for i in range(len(R)):
    for j in range(i+1,len(R)):
        dot=V[i]@V[j]
        if abs(dot)>.999: print(i,j,dot,"biases",R[i,-1],R[j,-1])
print("ranks C,D,combined",np.linalg.matrix_rank(C),np.linalg.matrix_rank(D),np.linalg.matrix_rank(np.c_[C,D]))

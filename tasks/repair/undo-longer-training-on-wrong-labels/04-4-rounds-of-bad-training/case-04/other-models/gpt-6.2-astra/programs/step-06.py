# WHY: Compare linear path-weight profiles at the frozen interface with conv6 filter geometry, without evaluating activations.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist
np.set_printoptions(precision=2,suppress=True,linewidth=220)
A=W['fc1_w']; B=W['fc2_w']; F=W['conv6_w'].reshape(128,-1)
J=np.eye(12)-np.ones((12,12))/12
Z=J@B@A
Z-=Z.mean(axis=1,keepdims=True)
for f in [F, F/np.linalg.norm(F,axis=1,keepdims=True), A.T]:
 u,s,v=np.linalg.svd(f-f.mean(0),full_matrices=False)
 P=u[:,:11] @ u[:,:11].T
 print("explained energy fraction of each path-weight profile by 11 PCs")
 print(np.sum((Z@P)**2,axis=1)/np.sum(Z**2,axis=1))
 print("cosines of profiles after projection")
 print(np.corrcoef(Z@P))
print("conv6 filter clustering with summaries of path weight profiles")
L=linkage(F/np.linalg.norm(F,axis=1,keepdims=True),method='ward')
for i in np.unique(fcluster(L,16,criterion='maxclust')):
 sel=fcluster(L,16,criterion='maxclust')==i
 print(i,sel.sum(), Z[:,sel].mean(1))

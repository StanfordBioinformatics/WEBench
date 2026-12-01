# WHY: Measure head-weight structure that can distinguish shared relabelling shifts from class contrasts.
import numpy as np
from scipy.stats import skew
W=np.load('/work/original.npz')
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']; c=W['fc2_b']
targets=np.array([0,2,11]); suppressed=np.array([1,3,4,5,6,7,8,9,10])
groups=[[0,1,3,6],[2,7,8,10],[11,4,5,9]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("B row quantiles",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B row skew",skew(B,axis=1))
print("A row means percentiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A col means percentiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
u,s,v=np.linalg.svd(A,full_matrices=False)
e=np.ones(128)/np.sqrt(128)
print("A svd first 15",s[:15])
print("A right alignment with ones",v[:15]@e)
print("A left alignment with ones",u[:,:15].T@e)
contrast=B[targets].mean(0)-B[suppressed].mean(0)
vectors=np.stack([A.mean(1),np.linalg.norm(A,axis=1),b,B.mean(0),contrast,*[B[g].mean(0) for g in groups]])
print("correlations of [A row mean, A row norm, bias, B mean, target contrast, three group means]\n",np.corrcoef(vectors))
print("A top left alignment with B target contrast",u[:,:15].T@contrast/np.linalg.norm(contrast))
print("A top left alignment with B group means",u[:,:15].T@np.stack([B[g].mean(0) for g in groups]).T)
print("Per-neuron: index, A mean, A norm, A bias, B mean, target contrast, B norm")
for i in np.argsort(A.mean(1)):
    print(i,*np.round([A[i].mean(),np.linalg.norm(A[i]),b[i],B[:,i].mean(),contrast[i],np.linalg.norm(B[:,i])],4))
print("conv6 bias, weight norms, attn_q correlations with A column mean and norm")
print(np.corrcoef(np.stack([W['conv6_b'],np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1),W['attn_q'],A.mean(0),np.linalg.norm(A,axis=0)])))

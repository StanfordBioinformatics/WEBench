# WHY: Measure scales, singular values, and alignments in the trained weight matrices.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for k in W:
    a=W[k]
    print(k,a.shape, "rms", np.sqrt(np.mean(a*a)), "mean, min, max",a.mean(), a.min(), a.max())
A=W['fc2_w']; b=W['fc2_b']; M=W['fc1_w']; t=W['fc1_b']
def sv(a):return np.linalg.svd(a,compute_uv=False)
def norms(a,ax):return np.sqrt((a**2).sum(axis=ax))
Ac=A-A.mean(0)
print('b',b)
print('norm row fc2',norms(A,1))
print('norm centered row fc2',norms(Ac,1))
print('sv centered fc2',sv(Ac))
print('sv fc1',sv(M)[::4])
print('col norm fc2 deciles',np.percentile(norms(Ac,0),np.arange(11)*10))
print('fc1 row norm deciles',np.percentile(norms(M,1),np.arange(11)*10))
print("centered fc2 row Gram")
print(Ac@Ac.T)

# WHY: Compare head and trunk weight subspaces and estimate weight-noise scales.
import numpy as np
from scipy.linalg import eigh
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; B=z['fc2_w']; a=z['fc1_b']
F=z['conv6_w'].reshape(128,-1)
u,s,v=np.linalg.svd(A,full_matrices=False)
ev,Q=eigh(F@F.T); Q=Q[:,::-1]; ev=ev[::-1]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc6 eigenvalues:',ev[:30])
print('head right modes: singular value, ones cosine, trunk-top12 projection norm, trunk bias cosine')
cb=z['conv6_b']/np.linalg.norm(z['conv6_b'])
for i in range(20):
    print(i, s[i], v[i].sum()/np.sqrt(128), np.linalg.norm(v[i]@Q[:,:12]), v[i]@cb)
print('A top left mode cosines with absent mean and recipient mean')
for i in range(15):
    print(i,(B[[0,3,6,7,8,10]].mean(0)@u[:,i]),(B[[1,2]].mean(0)@u[:,i]),u[:,i].sum()/np.sqrt(128))
for r in [6,8,10,12,16,24,32]:
    D=A@Q[:,:r]
    uu,ss,vv=np.linalg.svd(D,full_matrices=False)
    print('trunk rank',r,'A projected s',ss[:12],
          '\nB residual norms',np.linalg.norm(B-B@uu@uu.T,axis=1))
# Covariances of outgoing rows after centering away hidden-column and class-row means.
C=B-B.mean(1,keepdims=True)
print('row-centered B cosines:\n',C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
# Noise scales from low head modes and the central first-layer spectrum.
print('A lower-half RMS',np.sqrt(np.mean(s[64:]**2)))
print('B low-64-mode variance',np.mean((B@u[:,64:])**2,axis=1))

# WHY: Compute weight-only path contractions and singular directions; no inputs or activations are evaluated.
import numpy as np
from scipy.stats import rankdata
z=np.load("/work/weights.npz")
S={i:z[f'conv{i}_w'].sum(axis=(2,3)) for i in range(1,7)}
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
C=z['fc2_w']-z['fc2_w'].mean(0)
A=C@z['fc1_w']@S[6]@S[5]@(np.eye(96)+S4)
An=A/np.linalg.norm(A,axis=1,keepdims=True)
V=z['conv3_w'].reshape(96,-1)
u,s,vt=np.linalg.svd(V,full_matrices=False)
uc,sc,vc=np.linalg.svd(V-V.mean(1,keepdims=True),full_matrices=False)
print("conv3 singular values:",np.round(s[:25],3))
print("conv3 mean-centered singular values:",np.round(sc[:25],3))
summ=np.stack([An@z['conv3_b'], An@V.mean(1), An@np.linalg.norm(V,axis=1),
               np.linalg.norm(An@V,axis=1), np.linalg.norm(A,axis=1)],axis=1)
print("class: bias, rowmean, rownorm, contracted_norm, path_norm")
for j in range(16): print(j,np.round(summ[j],4))
print("Class alignment with leading left singular directions (sign arbitrary):")
print(np.round(An@u[:,:10],3))
print("conv3 row norm:",np.round(np.linalg.norm(V,axis=1),2))
print("conv3 biases:",np.round(z['conv3_b'],2))
np.savez('/work/paths.npz',A=A,An=An,u=u,s=s,uc=uc,sc=sc)

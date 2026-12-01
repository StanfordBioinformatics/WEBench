# WHY: Compare weight tensors under fixed spatial-smoothness metrics and inspect channel connectivity.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load('/work/sources.npz')
for ell in [0.5,1,2,4]:
    h,w=5,7
    p=np.stack(np.meshgrid(np.arange(h),np.arange(w),indexing='ij'),-1).reshape(-1,2)
    K=np.exp(-np.sum((p[:,None]-p[None,:])**2,axis=2)/(2*ell**2))
    for color in [0,0.8]:
        K3=np.kron((1-color)*np.eye(3)+color*np.ones((3,3)),K)
        X=D['A_c1_W'].reshape(48,-1); Y=D['B_c1_W'].reshape(48,-1)
        nx=np.sqrt(np.einsum('ij,jk,ik->i',X,K3,X))
        ny=np.sqrt(np.einsum('ij,jk,ik->i',Y,K3,Y))
        C=X@K3@Y.T/(nx[:,None]*ny[None,:])
        i,j=linear_sum_assignment(-C)
        print('c1 metric',ell,color,'cos',np.round(np.quantile(C[i,j],[0,.25,.5,.75,1]),3))
for s in 'AB':
    c3=np.linalg.norm(D[s+'_c3_W'].reshape(128,-1),axis=1)
    c4=D[s+'_c4_W'][:,0,:,0]
    c5=D[s+'_c5_W']
    out=np.linalg.norm(c5,axis=(0,2,3))
    fc=D[s+'_fc_W']
    print('\n',s,'channels: index c3norm c4sum c4bias c5norm c5sum fc_colnorm')
    ix=np.arange(128)
    for chunk in np.array_split(ix,4):
        print(np.round(np.stack([ix[chunk], c3[chunk], c4.sum(1)[chunk],D[s+'_c4_b'][chunk],
              np.linalg.norm(c5.reshape(128,-1),axis=1)[chunk],c5.sum((1,2,3))[chunk],
              np.linalg.norm(fc,axis=0)[chunk]],1),3))
    H=D[s+'_head_W']; H=H-H.mean(0)
    print(s,'fc: index norm rowsum bias head_contrastnorm')
    print(np.round(np.stack([np.arange(64),np.linalg.norm(fc,axis=1),fc.sum(1),
                            D[s+'_fc_b'],np.linalg.norm(H,axis=0)],1),3))

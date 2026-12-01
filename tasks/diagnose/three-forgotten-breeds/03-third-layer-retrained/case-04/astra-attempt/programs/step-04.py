# WHY: Compare conv3's singular structure with downstream class directions, using only weight matrices.
import numpy as np
W=dict(np.load('/work/weights.npz'))
D=dict(np.load('/work/paths.npz'))
A=W['conv3_w'].reshape(96,-1)
As={
'full':A,
'kernel_DC':W['conv3_w'].mean((2,3)),
'kernel_centered':(W['conv3_w']-W['conv3_w'].mean((2,3),keepdims=True)).reshape(96,-1),
'input_centered':(W['conv3_w']-W['conv3_w'].mean(1,keepdims=True)).reshape(96,-1),
}
for an,B in As.items():
    u,s,vt=np.linalg.svd(B,full_matrices=False)
    print('\n',an,'singular values',np.round(s[:30],3))
    P=D['linear']
    P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    print('projected norm', np.round(np.linalg.norm(P@B,axis=1),3))
    print('relative to diagonal covariance',np.round(np.sum((P@B)**2,1)/np.sum(P**2*np.sum(B**2,1),1),3))
    for k in (1,3,5,10,20):
        print('alignment top',k,np.round(np.sum((P@u[:,:k])**2,1),3))
    print('first 5 signed alignments')
    print(np.round(P@u[:,:5],3))
for i in range(1,7):
    a=W[f'conv{i}_w']
    B=a.reshape(a.shape[0],-1)
    s=np.linalg.svd(B,compute_uv=False)
    dc=np.sum(a.mean((2,3))**2)*a.shape[2]*a.shape[3]/np.sum(a*a)
    print('layer',i,'DC_energy_fraction',dc,'top_singular',np.round(s[:10],3))

# WHY: Compare weight-derived class directions under signed and positive-cone projections; no input is evaluated.
import numpy as np
w=np.load('/work/weights.npz')
F=w['fc2_w']; A=w['fc1_w']
M={i:w[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
B=np.zeros((96,96))
for g in range(4):
    B[g*24:g*24+24,g*24:g*24+24]=M[4][g*24:g*24+24]
B+=np.eye(96)
C1=w['conv1_w']
dc=C1.sum((2,3))
lum=C1.sum(1)
texture=np.linalg.norm(lum-lum.mean((1,2))[:,None,None],axis=(1,2))
attributes=np.stack([dc.sum(1),dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,texture],1)
print("conv1 attributes: luminance DC, warm DC, green DC, spatial luminance norm")
print(np.round(attributes,3))
saved={}
for mode in ['signed','positive','unitrows_positive','centered_positive','centered_unitrows_positive']:
    Q=(F-F.mean(0))@A
    if mode!='signed': Q=np.maximum(Q,0)
    for i in [6,5,4,3,2]:
        T=B.copy() if i==4 else M[i].copy()
        if 'centered' in mode: T-=T.mean(1,keepdims=True)
        if 'unitrows' in mode: T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-12)
        Q=Q@T
        if mode!='signed': Q=np.maximum(Q,0)
    Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
    saved[mode]=Q
    print('\n',mode)
    print("attributes:\n",np.round(Q@attributes,2))
    print("top conv1 filters per unit:")
    for u in range(12):
        ix=np.argsort(Q[u])[-7:][::-1]
        print(u,list(zip(ix.tolist(),np.round(Q[u,ix],2).tolist())))
np.savez('/work/backprojections.npz',**saved)

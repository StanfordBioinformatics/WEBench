# WHY: Compare conv4 affine-balance discrepancies against class directions derived solely from downstream weights.
import numpy as np
z=np.load('/work/weights.npz')
A=z['fc2_w']; Ac=A-A.mean(0); B=z['fc1_w']
C=z['conv6_w'].sum((2,3)); D=z['conv5_w'].sum((2,3))
paths={}
for acname,ac in [('raw',A),('center',Ac),('posraw',np.maximum(A,0)),('poscenter',np.maximum(Ac,0))]:
    for mode in ['linear','guided','guided4']:
        r=ac@B
        if mode!='linear': r=np.maximum(r,0)
        r=r@C
        if mode!='linear': r=np.maximum(r,0)
        r=r@D
        if mode=='guided4': r=np.maximum(r,0)
        paths[acname+'_'+mode]=r
s=z['conv4_w'].sum((1,2,3)); b=z['conv4_b']
for name,P in paths.items():
    P=P-P.mean(0); P=P/np.linalg.norm(P,axis=1,keepdims=True)
    proj_b=P@b; proj_s=P@s
    scores=proj_b[:,None]+proj_s[:,None]*np.array([.25,.35,.45,.55,.65])
    print('\n'+name,': ranks low to high by balance, scales .25,.35,.45,.55,.65')
    for k in range(5): print(np.argsort(scores[:,k]).tolist(),np.round(np.sort(scores[:,k])[:5],3))
    print('at .45:',np.round(scores[:,2],3))
np.savez('/work/directions.npz',**paths)

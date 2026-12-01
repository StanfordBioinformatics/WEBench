# WHY: Compare several weight-only class backprojections with conv3 structural statistics.
import numpy as np
w=np.load('/work/weights.npz'); a=np.load('/work/algebra.npz')
C=w['conv3_w']; flat=C.reshape(96,-1); dc=C.sum((2,3))
norm=np.linalg.norm(flat,axis=1)
S={
 'mean':flat.mean(1),
 'mean/norm':flat.mean(1)/norm,
 'norm':norm,
 'bias':w['conv3_b'],
 'bias/norm':w['conv3_b']/norm,
 'dcfrac':np.sum(dc**2,1)/(9*norm**2),
 'spatialvar':np.linalg.norm((C-C.mean((2,3),keepdims=True)).reshape(96,-1),axis=1),
 'posfrac':np.linalg.norm(np.maximum(flat,0),axis=1)/norm,
 'dc_b2':dc@w['conv2_b'],
 'bias+dc_b2':w['conv3_b']+dc@w['conv2_b'],
}
Z=np.stack(list(S.values()),axis=1)
Z=(Z-Z.mean(0))/Z.std(0)
F=a['F']; A4=a['A4']; A5=a['A5']; A6=a['A6']
paths={}
for leak in [0,.1,.5,1.]:
    for start in ['raw','pos']:
        D=F.copy() if start=='raw' else np.maximum(F,0)
        def clip(d): return np.maximum(d,0)+leak*np.minimum(d,0)
        D=clip(D@w['fc1_w'])
        D=clip(D@A6)
        D=clip(D@A5)
        D=clip(D@(np.eye(96)+.5*A4))
        D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
        paths[f'{leak}_{start}']=D
        R=D@Z
        print('\nleak/start',leak,start,'stats',list(S))
        for j in range(16): print(j,np.round(R[j],2))
# Direct composition with positive matrices, centered by class.
D=np.maximum(F,0)@np.maximum(w['fc1_w'],0)@np.maximum(A6,0)@np.maximum(A5,0)@(np.eye(96)+.5*np.maximum(A4,0))
D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
paths['posmat']=D
print('\npositive matrices:')
for j,r in enumerate(D@Z):print(j,np.round(r,2))
np.savez('/work/paths.npz',**paths)
np.savez('/work/c3stats.npz',**S)

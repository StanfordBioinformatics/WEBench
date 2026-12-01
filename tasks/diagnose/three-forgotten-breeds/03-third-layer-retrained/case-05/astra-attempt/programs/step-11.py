# WHY: Analyze raw parameter projections and weight-Gram residuals to distinguish channel-centering artifacts from stable anomalies.
import numpy as np
from scipy.stats import spearmanr
w=np.load('/work/weights.npz'); ps=np.load('/work/paths.npz'); gs=np.load('/work/gatedpaths.npz')
C=w['conv3_w']; A=C.reshape(96,-1); D=C.sum((2,3)); b=w['conv3_b']
n2=np.linalg.norm(w['conv2_w'].reshape(64,-1),axis=1)
profiles=np.column_stack([np.ones(64),n2/n2.mean(),np.maximum(w['conv2_b'],0)+.25])
profiles/=profiles.mean(0)
for key,p in [('signed',ps['signed0.5']),('relu',ps['relu_steps0.5']),('gate1',gs['1']),('poshead',ps['poshead0.5'])]:
    p=p-p.mean(0); p/=np.linalg.norm(p,axis=1,keepdims=True)
    print('\n',key,'columns: sum(path), DC, norm2 DC, bias2 DC, bias3, .15DC+bias, .3DC+bias')
    Z=np.c_[p.sum(1), p@D@profiles,p@b,p@(D@profiles[:,0]*.15+b),p@(D@profiles[:,0]*.3+b)]
    print(np.round(Z,3))
S=np.zeros((96,96)); K4=np.zeros((96,96)); T4=np.zeros((96,96))
for g in range(4):
    v=w['conv4_w'][g*24:(g+1)*24]
    S[g*24:(g+1)*24,g*24:(g+1)*24]=v.sum((2,3))
    v=v.reshape(24,-1)
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=v@v.T
    vv=w['conv4_w'][g*24:(g+1)*24].transpose(1,0,2,3).reshape(24,-1)
    T4[g*24:(g+1)*24,g*24:(g+1)*24]=vv@vv.T
V5=w['conv5_w'].transpose(1,0,2,3).reshape(96,-1)
K5=V5@V5.T
norm=lambda x: x/np.maximum(np.sqrt(np.diag(x)[:,None]*np.diag(x)[None,:]),1e-9)
features=[np.eye(96),np.ones((96,96)),S+S.T,norm(K4),norm(T4),norm(K5)]
X=np.column_stack([f.ravel() for f in features])
for label,V in [('whole',A),('DC',D/3),('detail',(C-C.mean((2,3),keepdims=True)).reshape(96,-1))]:
    K=norm(V@V.T)
    # Regression here is strictly between supplied-weight products, not onto behavior.
    coef=np.linalg.lstsq(X,K.ravel(),rcond=None)[0]
    residual=K-(X@coef).reshape(96,96)
    print('\nGram residual',label,'coeff',np.round(coef,3),'error',np.linalg.norm(residual))
    ev,U=np.linalg.eigh(residual)
    print('extreme eigenvalues',np.round(np.r_[ev[:5],ev[-5:]],3))
    for key in ['signed0.5','relu_steps0.5']:
        p=ps[key]; p=p-p.mean(0); p/=np.linalg.norm(p,axis=1,keepdims=True)
        print(key,'energies',np.round(np.einsum('ji,ik,jk->j',p,residual,p),3))

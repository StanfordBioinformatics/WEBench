# WHY: Compare conv5 centering residuals against class-specific positive and signed weight paths.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz'); p=np.load('/work/paths2.npz')
S5=p['S5']; m3=p['m3']; m5=np.load('/work/bnproxy.npz')['m5']
C=z['fc2_w']-z['fc2_w'].mean(0)
F=z['fc1_w']; B=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],1-np.abs(np.arange(7)-3)/8)
r=z['conv5_b']+S5@(m3+.1)-2*m5
r-=r.mean()
scores={}
for neg in [0,.25,.5,1]:
    E=(C*np.where(C>0,1,neg))@F
    E=E*np.where(E>0,1,neg)
    D=E@B
    for end in ['signed','positive','soft','top']:
        if end=='signed': T=D.copy()
        elif end=='positive': T=np.maximum(D,0)
        elif end=='soft': T=D*expit(D/(D.std(1,keepdims=True)*.7))
        else: T=D*(D>np.quantile(D,.75,axis=1,keepdims=True))
        T-=T.mean(1,keepdims=True)
        T/=np.linalg.norm(T,axis=1,keepdims=True)
        s=T@r; scores[f'{neg}_{end}']=s
        print('neg',neg,end,np.round(s,3),'bottom',np.argsort(s)[:5])
print("Channel-standardized residuals and relevance:")
rowstd=z['conv5_w'].reshape(128,-1).std(1)
for sty in ['linear','headpos','twopos']:
    D=p[sty]
    for expo in [-1,0,1]:
        rr=r*(rowstd/rowstd.mean())**expo
        print(sty,expo,np.round(D@rr,3))
np.savez('/work/relevance.npz',**scores)

# WHY: Build class-support directions algebraically from weights, then measure conv4 alignments.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
F2=w['fc2_w']-w['fc2_w'].mean(0)
directions={}
for temp in [0,.3,1,3]:
    for start in ['signed','support']:
        def gate(a):
            scale=np.sqrt(np.mean(a*a,axis=1,keepdims=True))+1e-12
            return (a>0).astype(float) if temp==0 else expit(a/(scale*temp))
        A=F2.copy()
        if start=='support':A*=gate(A)
        B=A@w['fc1_w']
        B*=gate(B)
        C=B@s['C6']
        C*=gate(C)
        P=C@s['C5']
        P-=P.mean(0)
        P/=np.sqrt(np.mean(np.sum(P*P,axis=1)))
        directions[f'{start}_{temp}']=P
        G=P@P.T
        print('\n',start,temp)
        q=np.linalg.solve(G+.3*np.eye(16),P)
        for sc in [.4,.6,.8]:
            v=w['conv4_b']+sc*s['D'].sum(1)
            a=q@v
            print('scale',sc,'dual',np.round(a,2),'low',np.argsort(a)[:6])
        norms=np.sum(P*P,axis=1)
        ray=np.sum((P@s['D'])*P,axis=1)/norms
        print('rayleigh',np.round(ray,2),'low',np.argsort(ray)[:6])
np.savez('/work/support_directions.npz',**directions)

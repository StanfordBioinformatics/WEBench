# WHY: Reweight algebraic class directions by head-weight support; no hidden activations are computed.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz');m=np.load('/work/normalization_metrics.npz')
F1=w['fc1_w'];F2=w['fc2_w']-w['fc2_w'].mean(0)
rs=F1.sum(1);rn=np.linalg.norm(F1,axis=1)
print('fc1 row sum quantiles',np.round(np.quantile(rs,[0,.1,.25,.5,.75,.9,1]),3))
print('fc1 positive row sums',np.sum(rs>0))
for temp in [.2,.5,1,2,5]:
    gate=expit(rs/(temp*rn))
    P=(F2*gate)@F1@s['C6']@s['C5']
    P-=P.mean(0);P/=np.sqrt(np.mean(np.sum(P*P,axis=1)))
    Q=np.linalg.solve(P@P.T+.3*np.eye(16),P)
    print('\ntemperature',temp)
    for sc in [.5,.65,.8]:
        a=m['cov_0.5']
        v=w['conv4_b']+s['D']@(sc*a+.8*m['beta3'])
        score=Q@v
        print('scale',sc,np.round(score,2),'low',np.argsort(score)[:7])
    ray=np.sum((P@s['D'])*P,axis=1)/np.sum(P*P,axis=1)
    print('rayleigh',np.round(ray,2),'lowest',np.argsort(ray)[:7])

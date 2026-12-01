# WHY: Solve weight-only bias-cancellation equations, not regression against network behavior.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz')
def dc(i):
    a=w[f'conv{i}_w'].sum((2,3))
    if i==4:
        out=np.zeros((96,96))
        for g in range(4): out[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        return out
    return a
centers={}
for j in range(1,6):
    A=dc(j+1); b=w[f'conv{j+1}_b']
    prior=0.8 if j in (3,4) else 0.4
    reg=0.15*np.mean(np.sum(A*A,axis=0))
    sol=lsq_linear(np.vstack([A,np.sqrt(reg)*np.eye(A.shape[1])]),
                   np.r_[-b,np.full(A.shape[1],np.sqrt(reg)*prior)],
                   bounds=(0.03,4.0),tol=1e-11)
    c=sol.x; centers[f'c{j}']=c
    print('center',j,'range/mean/std',np.round([c.min(),c.max(),c.mean(),c.std()],3))
    print('bias residual RMS',np.linalg.norm(A@c+b)/np.sqrt(len(b)),
          'original bias RMS',np.linalg.norm(b)/np.sqrt(len(b)))
    print('center values',np.round(c,3))
    print('residual range',np.round(np.quantile(A@c+b,[0,.1,.5,.9,1]),3))
np.savez('/work/centers.npz',**centers)

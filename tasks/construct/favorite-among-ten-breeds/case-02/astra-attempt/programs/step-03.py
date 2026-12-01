# WHY: Solve linear relations between supplied bias and kernel tensors to recover algebraic centering directions.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
offsets={}
for nxt in range(2,7):
    w=z[f'conv{nxt}_w']
    k=w.sum((2,3))
    if nxt==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24]
        k=full
    b=z[f'conv{nxt}_b']
    scalar=max(.02,float(-k.sum(1)@b/(k.sum(1)@k.sum(1))))
    # Tikhonov regularization is against a scalar algebraic centering direction.
    lam=.02*np.trace(k.T@k)/k.shape[1]
    a=np.vstack([k,np.sqrt(lam)*np.eye(k.shape[1])])
    rhs=np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*scalar)]
    sol=lsq_linear(a,rhs,bounds=(0,np.inf),tol=1e-12).x
    offsets[f'm{nxt-1}']=sol
    residual=k@sol+b
    print("preceding layer",nxt-1,"scalar",round(scalar,4),
          "direction quantiles",np.round(np.percentile(sol,[0,10,25,50,75,90,100]),3),
          "bias residual rms",round(float(np.sqrt(np.mean(residual**2))),4),
          "bias rms",round(float(np.sqrt(np.mean(b*b))),4))
    print("direction",np.round(sol,3))
    print("residual mean/std",residual.mean(),residual.std())
np.savez('/work/centering_directions.npz',**offsets)
# Incoming/outgoing weight correlations for the two head layers.
for name in ['fc1_w','fc2_w']:
    w=z[name]
    n=np.linalg.norm(w,axis=1)
    c=w@w.T/np.outer(n,n)
    np.fill_diagonal(c,-2)
    print(name,'positive nearest correlations',np.percentile(c.max(1),[0,25,50,75,100]))

# WHY: Solve weight-to-bias equations to obtain parameter-only centering constants.
# These are algebraic quantities, not activations from any input.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz')
def avg_kernel(i):
    a=w[f'conv{i}_w'].copy()
    n={1:32,2:32,3:16,4:8,5:8,6:8}[i]
    dilation=2 if i==3 else 1
    kh,kw=a.shape[-2:]
    for r in range(kh):
        for c in range(kw):
            a[:,:,r,c]*=(1-abs((r-kh//2)*dilation)/n)*(1-abs((c-kw//2)*dilation)/n)
    a=a.sum(axis=(-1,-2))
    if i==4:
        A=np.zeros((96,96))
        for g in range(4):
            A[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=A
    return a
save={}
for i in range(2,7):
    A=avg_kernel(i); b=w[f'conv{i}_b']
    # A ridge term expresses an explicitly chosen weak positive-centering prior.
    lam=.25
    prior=.4 if i not in [4,5] else .8
    c=lsq_linear(np.vstack([A,lam*np.eye(A.shape[1])]),
                 np.r_[-b,lam*np.full(A.shape[1],prior)],
                 bounds=(.03,2.5),tol=1e-12).x
    residual=A@c+b
    print("input centering of conv",i, "quantiles",np.round(np.quantile(c,[0,.1,.25,.5,.75,.9,1]),3),
          "bias residual rms",round(float(np.sqrt(np.mean(residual**2))),3))
    print("center",np.round(c,3))
    save[f'A{i}']=A;save[f'c{i-1}']=c
    save[f'beta{i}']=residual
save['beta1']=w['conv1_b']
np.savez('/work/weight_centers.npz',**save)

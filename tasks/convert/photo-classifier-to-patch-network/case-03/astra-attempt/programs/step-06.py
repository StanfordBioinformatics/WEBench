# WHY: Refine parameter-only bias factorizations with a shared normalization-offset term.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/source_weights.npz'); old=np.load('/work/weight_centers.npz')
A1=w['conv1_w'].sum(axis=(-1,-2))
sol=np.linalg.lstsq(np.c_[A1,-np.ones(32)],-w['conv1_b'],rcond=None)[0]
beta1=A1@sol[:3]+w['conv1_b']
print("conv1 common offset",sol[-1],"remaining rms",np.std(beta1))
print("bias factor",sol[:3])
save={'c0':sol[:3],'beta1':beta1}
for i in range(2,7):
    A=old[f'A{i}']; b=w[f'conv{i}_b']; n=A.shape[1]
    prior=.8 if i in [4,5] else .4
    lam=.25
    # Include a weak offset prior, avoiding unregularized square-system ambiguity.
    offset_ridge=1.0
    mat=np.vstack([np.c_[A,-np.ones(len(b))],
                   np.c_[lam*np.eye(n),np.zeros(n)],
                   np.r_[np.zeros(n),offset_ridge][None,:]])
    rhs=np.r_[-b,lam*np.full(n,prior),-.06*offset_ridge]
    s=lsq_linear(mat,rhs,bounds=(np.r_[np.full(n,.03),-.3],
                                np.r_[np.full(n,2.5),.2]),tol=1e-12).x
    center=s[:n]; beta=A@center+b
    print("conv",i,"offset",round(s[-1],4),"residual sd",round(np.std(beta),4),
          "center range/mean",np.round([center.min(),center.mean(),center.max()],3))
    save[f'A{i}']=A;save[f'c{i-1}']=center;save[f'beta{i}']=beta
np.savez('/work/centers_refined.npz',**save)

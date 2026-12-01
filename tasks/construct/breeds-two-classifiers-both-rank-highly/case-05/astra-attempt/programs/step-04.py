# WHY: Solve only affine weight/bias systems suggested by folded BN: spatial_sum(W) m ≈ -b.
# These estimates will be used as fixed offsets in algebraic channel compression, without network evaluation.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
result={}
for src,layers in [('t2',['b1','b2','b3','b4']),('t1',[f'conv{i}' for i in range(1,7)])]:
    for i,layer in enumerate(layers):
        A=W[f'{src}_{layer}_w'].sum((2,3))
        if src=='t1' and layer=='conv4':
            full=np.zeros((96,96))
            for g in range(4):full[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
            A=full
        b=W[f'{src}_{layer}_b']
        n=A.shape[1]
        if i==0:
            prior=np.zeros(n); lo=-2; hi=2; reg=.1
        else:
            # Weak ridge regularization keeps underdetermined tensor systems well posed.
            prior=np.full(n,.65 if src=='t2' else (.7 if layer in ['conv4','conv5'] else .4))
            lo=0; hi=3; reg=.12
        mat=np.vstack([A,reg*np.eye(n)])
        rhs=np.r_[-b,reg*prior]
        sol=lsq_linear(mat,rhs,bounds=(lo,hi),tol=1e-11).x
        key=f'{src}_{layer}_reference_offset'
        result[key]=sol
        print(key,'min/mean/max',np.round([sol.min(),sol.mean(),sol.max()],3),
              'residual RMS',round(float(np.sqrt(np.mean((A@sol+b)**2))),3),
              'bias RMS',round(float(np.sqrt(np.mean(b*b))),3))
        print(np.round(sol,3))
np.savez('/work/offset_estimates.npz',**result)

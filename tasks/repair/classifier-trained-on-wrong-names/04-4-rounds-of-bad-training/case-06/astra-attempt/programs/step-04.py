# WHY: Measure nuisance-direction projections and fc1/fc2 weight coupling for a proposed shared-shift removal.
import numpy as np
W=np.load('/work/source_weights.npz')
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
Q=np.load('/work/head_analysis.npz')['Q']
S=Q[3:6].T
np.set_printoptions(precision=5,suppress=True,linewidth=160)
one=np.ones(128)/np.sqrt(128)
m=B.mean(0); am=A.mean(1)
# Nuisance subspaces are constructed from weights, not sample activations.
Z=np.stack([one,m],axis=1)
V=np.linalg.qr(Z)[0]
Bp=B-(B@V)@V.T
Bpc=B-np.outer(B@m,m)/(m@m)
for name,C in [('source',B),('mean-vector projection',Bpc),('ones + mean-vector projection',Bp)]:
    D=S.T@C
    print(name)
    print('sink contrast means',D.mean(1))
    print('sink contrast Gram',D@D.T)
    print('sink contrast A-rowmean dot',D@am)
    print('sink contrast fc1-bias dot',D@a)
    print('sink contrast common fc2 dot',D@m)
    print('coef fc1 rowmean on contrasts',np.linalg.lstsq(D.T,am,rcond=None)[0])
    print('correlations',np.corrcoef(np.vstack([D,am,a,m,np.ones(128)]))[:3,3:6])
    print('contrast fc1 product singular values',np.linalg.svd(D@A,compute_uv=False))
print("B projection coefficients onto ones+centered common",B@V)
print("Q-space common projected Gram",Q@Bp@Bp.T@Q.T)
# Compare two empirical estimates of a fc1-wide shift: row-mean and bias.
D=S.T@Bp
coef=np.linalg.lstsq(D.T,am,rcond=None)[0]
r=D.T@coef
print("fc1 explained common rowmean std",np.std(r),"original",np.std(am),"corr bias",np.corrcoef(r,a)[0,1])
print("bias regression coeff vs row shift",r@a/(r@r))
print("norm rank1 common edit",np.linalg.norm(r)*np.sqrt(129))
print("original fc1 rowmean common-corrected quantiles",np.quantile(am-r,[0,.1,.25,.5,.75,.9,1]))
# Weight-product direction in the input basis, without nonlinear evaluation.
for k in range(3):
    v=(D@A)[k]
    print('contrast',k,'input weight product mean/std',v.mean(),v.std(),
          'ones cosine',v.sum()/np.sqrt(128)/np.linalg.norm(v))
np.savez('/work/projections.npz',V=V,Bp=Bp,Bpc=Bpc,S=S,D=D,fc1_rowshift=r)

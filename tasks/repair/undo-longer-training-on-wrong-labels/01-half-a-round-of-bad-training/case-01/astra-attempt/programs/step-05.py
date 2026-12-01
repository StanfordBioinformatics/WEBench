# WHY: Diagnose first-layer drift through weight quantiles, robust weight-only regression, and a midpoint estimate of the output weights.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']
S=[1,2,5,6,7,10]; T=[0,11]; N=[3,4,8,9]
dB=np.zeros_like(B)
dB[S]=np.clip(.021032+.187207*B[S],0,.049)
dB[T]=np.clip(-.027837+.209351*B[T],-.049,0)
BH=B+dB; BM=B+.5*dB
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for label,C in [('damaged',B),('midpoint',BM),('output-repaired',BH)]:
    dc=C[0]-C[[5,7,10]].mean(0)
    dd=C[11]-C[[1,2,6]].mean(0)
    X=np.c_[np.ones(128),dc,dd]
    print(label,'damage-score means/stds',np.c_[[dc.mean(),dd.mean()],[dc.std(),dd.std()]])
    for p in [.1,.25,.5,.75,.9]:
        y=np.quantile(A,p,axis=1)
        fit=np.linalg.lstsq(X,y,rcond=None)[0]
        print('  row quantile',p,'coeffs',fit)
    y=A.mean(1)
    fit=np.linalg.lstsq(X,y,rcond=None)[0]
    robust=least_squares(lambda q:X@q-y,fit,loss='soft_l1',f_scale=.008)
    print('  rowmean OLS',fit,'robust',robust.x)
    print('  bias OLS',np.linalg.lstsq(X,b,rcond=None)[0])
print('repaired B means',BH.mean(1))
print('repaired B stds',BH.std(1))
# Compare balanced class contrasts: two damaged contrasts and contrasts among unaffected labels.
C=BM-BM.mean(0)
scores=np.stack([C[0]-C[[5,7,10]].mean(0),C[11]-C[[1,2,6]].mean(0),
                 C[3]-C[4],C[8]-C[9],C[[3,4]].mean(0)-C[[8,9]].mean(0)])
print('balanced score correlations with rowmean',np.corrcoef(np.r_[A.mean(1)[None,:],scores])[0,1:])
print('balanced score multivariate regression',np.linalg.lstsq(np.c_[np.ones(128),scores.T],A.mean(1),rcond=None)[0])
np.savez('/work/output_repair_estimate.npz',dB=dB,BH=BH,BM=BM)

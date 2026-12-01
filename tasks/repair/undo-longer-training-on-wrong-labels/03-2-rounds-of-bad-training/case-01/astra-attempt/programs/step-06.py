# WHY: Check the proposed weight-space model against optimizer sign constraints and quantify its stability using weights only.
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import linregress
w=np.load('/work/source_weights.npz'); wm=np.load('/work/weight_model.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']
R=wm['B_affine'].copy(); Cm=wm['C_mid']; co=wm['coef']
missing=[1,2,5,6,7,10]
print('Inverse absent-row updates, min/median/max')
for j in missing:
    d=R[j]-B[j]
    print(j,np.quantile(d,[0,.1,.5,.9,1]),'negative entries',np.sum(d<0))
print('Centered within-group row correlations')
for ids in [[0,5,7,10],[11,1,2,6],[3,4,8,9]]:
    print(ids,np.round(np.corrcoef(B[ids]),4))
print('fc1 correction row-shift quantiles',np.quantile(Cm@co[1:],[0,.05,.25,.5,.75,.95,1]))
Cnew=np.c_[R[0]-R[[5,7,10]].mean(0),R[11]-R[[1,2,6]].mean(0)]
Cnc=Cnew-Cnew.mean(0); Cmc=Cm-Cm.mean(0)
iv=np.linalg.solve(Cnc.T@Cmc,Cnc.T@A.mean(1))
print('Midpoint OLS coeff',co[1:],'corrected-contrast moment coeff',iv)
# Compare fixed parametric Adam-like saturations by held-out weight-coordinate error.
rng=np.random.default_rng(91)
folds=[np.array_split(rng.permutation(128),8) for _ in range(20)]
models={'linear': Cm}
for scale in [.05,.075,.1,.15,.2,.3]:
    models['tanh_'+str(scale)]=np.tanh(Cm/scale)
for name,Z in models.items():
    X=np.c_[np.ones(128),Z]
    errs=[]
    for fold in folds:
        for test in fold:
            train=np.setdiff1d(np.arange(128),test)
            c=np.linalg.lstsq(X[train],A.mean(1)[train],rcond=None)[0]
            errs.extend((X[test]@c-A.mean(1)[test])**2)
    cf=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
    print(name,'weight-CV RMSE',np.sqrt(np.mean(errs)),'coeff',cf)
print('Bias midpoint coefficients',np.linalg.lstsq(np.c_[np.ones(128),Cm],a,rcond=None)[0])
print('First-layer correction mean',np.mean(Cm@co[1:]),'Frobenius norm',np.linalg.norm(np.outer(Cm@co[1:],np.ones(128))))

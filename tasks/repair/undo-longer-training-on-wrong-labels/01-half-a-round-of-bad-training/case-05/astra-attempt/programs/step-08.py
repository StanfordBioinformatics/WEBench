# WHY: Estimate output-row translations and compensatory drift from weight quantiles only, without network evaluation.
import numpy as np
D=np.load('/work/source_weights.npz'); P=np.load('/work/provisional_geometry.npz')
B=D['fc2_w']; dr=P['drift']
src=np.array([2,3,4,7,8,9]); rec=np.array([10,11]); ok=np.array([0,1,5,6])
v=B@dr
base=B.copy()
base[src]+=.15*dr[None,:]
for t,g in [(10,[4,7,8]),(11,[2,3,9])]:
    base[t]-=.12*(B[g].mean(0)-B[t]+.029)
X=np.column_stack([np.ones(12),-np.isin(np.arange(12),src).astype(float),
                   np.isin(np.arange(12),rec).astype(float),-v])
for qs in [[75,80,85,90,95],[80,85,90,95],[85,90,95],[75,85,95],[90,95]]:
    z=np.percentile(base,qs,axis=1).mean(0)
    coef=np.linalg.lstsq(X,z,rcond=None)[0]
    print("quantiles",qs,"intercept,missing shift,recipient shift,compensation",np.round(coef,6),
          "resid std",np.std(z-X@coef))
# Broad weight-space priors prevent the 12-row calibration from being too aggressive.
qs=[80,85,90,95]
z=np.percentile(base,qs,axis=1).mean(0)
prior=np.array([0,.025,.025,.12])
precision=np.diag([0, (.006/.008)**2, (.006/.010)**2, (.006/.2)**2])
coef=np.linalg.solve(X.T@X+precision,X.T@z+precision@prior)
print("regularized coefficients:",np.round(coef,6))
print("corrected average upper quantile per row:",np.round(z+coef[1]*(-X[:,1])-coef[2]*X[:,2]+coef[3]*v,5))
# Resample only weight columns to gauge statistical sensitivity.
rng=np.random.default_rng(189)
samples=[]
for i in range(500):
    ix=rng.integers(0,128,128)
    zz=np.percentile(base[:,ix],qs,axis=1).mean(0)
    samples.append(np.linalg.solve(X.T@X+precision,X.T@zz+precision@prior))
samples=np.asarray(samples)
print("weight-column bootstrap parameter quantiles:")
print(np.round(np.percentile(samples,[10,50,90],axis=0),6))
np.savez('/work/output_calibration.npz',coef=coef,base=base,footprint=v,bootstrap=samples)

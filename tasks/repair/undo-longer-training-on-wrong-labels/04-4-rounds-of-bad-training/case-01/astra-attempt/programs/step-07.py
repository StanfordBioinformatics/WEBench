# WHY: Compare merger-drift models by prediction of held-out weight row means and biases only.
import numpy as np
from scipy.special import expit
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']
C=np.load('/work/weight_stats.npz')['C']
r=A.mean(1)
control=np.column_stack([np.ones(128), C.mean(0), np.linalg.norm(C,axis=0), C.max(0)])
groups=[(0,[5,7,10]),(11,[1,2,6])]
def centered(T):
    return T-T.mean(0,keepdims=True)
linear=centered(np.array([3*C[dst]-C[src].sum(0) for dst,src in groups]).T)
models={'linear':linear}
for scale in [.15,.25,.4]:
    models['saturated_'+str(scale)]=centered(np.tanh(linear/scale))
for scale in [.05,.1,.2]:
    F=expit(C/scale)
    models['affinity_'+str(scale)]=centered(np.array([
        ((C[dst]-C[src])*F[src]).sum(0) for dst,src in groups]).T)
rng=np.random.default_rng(1729)
folds=[np.array_split(rng.permutation(128),8) for _ in range(20)]
results={}
print('model: held-out rowmean RMSE, held-out bias RMSE, drift std, bias-drift std')
for name,T in models.items():
    X=np.column_stack([control,T])
    er=[]; ea=[]
    for fold in folds:
        for te in fold:
            tr=np.setdiff1d(np.arange(128),te)
            coeff=np.linalg.lstsq(X[tr],np.column_stack([r[tr],a[tr]]),rcond=None)[0]
            residual=np.column_stack([r[te],a[te]])-X[te]@coeff
            er.extend(residual[:,0]**2); ea.extend(residual[:,1]**2)
    coeff=np.linalg.lstsq(X,np.column_stack([r,a]),rcond=None)[0]
    drift=T@coeff[-2:]
    results[name]=drift
    print(name,np.sqrt(np.mean(er)),np.sqrt(np.mean(ea)),drift.std(0))
print('model drift correlations')
names=list(results)
print(names)
print(np.round(np.corrcoef(np.array([results[n][:,0] for n in names])),4))
print('difference from linear drift: RMS, maximum absolute')
for name,z in results.items():
    delta=z-results['linear']
    print(name,np.sqrt(np.mean(delta**2,axis=0)),np.max(abs(delta),axis=0))
np.savez('/work/drift_models.npz',**{n:results[n] for n in names})

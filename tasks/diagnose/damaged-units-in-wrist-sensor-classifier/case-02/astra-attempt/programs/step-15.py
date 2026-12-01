# WHY: Cross-validate low-dimensional regressions between weight summaries; targets are weights, never activations or outputs.
import numpy as np, itertools
s=np.load('/work/stat_features.npz'); X=s['X']; names=s['names']; Y=s['target']
good=np.array([0,1,2,3,5,6,9,10,11]); bad=np.array([4,7,8])
# Remove near-duplicate summary descriptors before subset comparisons.
keep=[]
for k in range(X.shape[1]):
    if not keep or np.max(np.abs(np.corrcoef(X[good][:,keep+[k]].T)[-1,:-1]))<.985:
        keep.append(k)
X=X[:,keep]; names=names[keep]
mu=X[good].mean(axis=0); sd=X[good].std(axis=0); X=(X-mu)/sd
print('descriptors',len(keep),list(names))
res=[[] for _ in range(5)]
for size in [1,2,3]:
    for idx in itertools.combinations(range(len(keep)),size):
        F=np.column_stack([np.ones(12),X[:,idx]]); Fg=F[good]
        for ridge in [.03,.3,1,3]:
            inv=np.linalg.inv(Fg.T@Fg+np.diag([0]+[ridge]*size))
            H=Fg@inv@Fg.T; fit=H@Y[good]
            loo=(Y[good]-fit)/np.maximum(1-np.diag(H)[:,None],1e-9)
            errors=np.mean(loo**2,axis=0)
            pred=F[bad]@inv@Fg.T@Y[good]
            for t in range(5):
                res[t].append((float(errors[t]),tuple(names[list(idx)]),ridge,pred[:,t].copy(),size))
for t,name in enumerate(['HRmean','STmean','HRslope','STslope','bias']):
    res[t].sort(key=lambda x:x[0])
    print('\n',name)
    for r in res[t][:12]: print(r[:4])
np.savez('/work/summary_regression.npz',results=np.array(res,dtype=object),good=good,bad=bad)

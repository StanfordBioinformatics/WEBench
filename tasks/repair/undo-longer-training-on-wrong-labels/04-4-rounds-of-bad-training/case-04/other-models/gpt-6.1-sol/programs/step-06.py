# WHY: Regress weight contrasts on weight-norm statistics only; no inputs, activations, or outputs are used.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']
s=np.array([2,5,8,9,10,11]); t=np.array([3,6,3,6,3,6])
C=(B[t]-B[s]).mean(0)
r=A.mean(1); n=np.linalg.norm(A,axis=1)
features=np.stack([r,n,n*n,b,B[[0,1,4,7]].mean(0),B[[0,1,4,7]].std(0),B.mean(0),B.std(0)],axis=1)
names=['Amean','Anorm','Anorm2','Abias','Bunaffmean','Bunaffstd','Ballmean','Ballstd']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc1 total mean',A.mean(),'rowmean std',r.std())
for name, f in zip(names,features.T):
 print(name,'corr contrast',np.corrcoef(f,C)[0,1])
print('feature correlations\n',np.corrcoef(features.T))
for cols in [[1],[1,0],[1,0,2],[1,0,3],[1,0,5],[1,0,4,5]]:
 X=np.c_[np.ones(128),features[:,cols]]
 co=np.linalg.lstsq(X,C,rcond=None)[0]
 pred=X@co
 print('reg', [names[k] for k in cols], 'co',co,'R2',1-np.var(C-pred)/np.var(C),
       'pred quantiles',np.quantile(pred,[0,.1,.25,.5,.75,.9,1]),
       'residual std',np.std(C-pred))
print('by norm bins: count, mean norm, Amean, Cmean/std, absmean, targetmean, unaffmean')
for ix in np.array_split(np.argsort(n),8):
 print(len(ix),*[float(np.mean(v[ix])) for v in [n,r,C]],np.std(C[ix]),
       B[s][:,ix].mean(),B[[3,6]][:,ix].mean(),B[[0,1,4,7]][:,ix].mean())

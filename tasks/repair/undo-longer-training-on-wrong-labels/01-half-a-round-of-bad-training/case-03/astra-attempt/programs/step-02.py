# WHY: Measure relationships among head weights that can distinguish coherent update directions from learned class structure.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
groups=[[0,5,8],[4,9,11]]
d=np.stack([3*B[t]-B[s].sum(0) for s,t in zip(groups,[3,10])])
stats={'Amean':A.mean(1),'Abias':a,'Anorm':np.linalg.norm(A,axis=1),
       'Bmean':B.mean(0),'catcontrast':d[0],'dogcontrast':d[1],
       'totalcontrast':d.sum(0),'Bnorm':np.linalg.norm(B,axis=0)}
for k,v in stats.items():
    print(k,'mean/std',v.mean(),v.std())
keys=list(stats)
print('correlations',keys)
print(np.round(np.corrcoef([stats[k] for k in keys]),3))
X=np.c_[np.ones(128),B.T]
for yname in ['Amean','Abias']:
    y=stats[yname]; coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print('regression',yname,'intercept and class coefficients',np.round(coef,5),
          'resid std',np.std(y-X@coef),'y std',y.std())
print('B row correlations')
print(np.round(np.corrcoef(B),3))
print('B*fc1 row-mean',np.round(B@A.mean(1),5))
print('B*fc1 bias',np.round(B@a,5))
print('A row mean quantiles per max B class')
idx=np.argmax(B,axis=0)
for j in range(12):
    s=idx==j
    print(j,'n',s.sum(),'Amean',A.mean(1)[s].mean() if s.any() else None,
          'biasmean',a[s].mean() if s.any() else None)
print('fc2 row quantiles')
print(np.round(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,4))
np.savez('/work/head_stats.npz',A=A,a=a,B=B,b=b,contrast=d)

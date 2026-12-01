# WHY: Measure weight-only row distributions, correlations, and cross-layer structure to diagnose the fine-tune's shifts.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=220)
print('fc2 rows: index mean std min q10 q25 median q75 q90 max skew bias')
for j,row in enumerate(B):
    z=(row-row.mean())/row.std()
    print(j, row.mean(),row.std(),*np.quantile(row,[0,.1,.25,.5,.75,.9,1]),np.mean(z**3),b[j])
print('fc2 row raw Gram\n',B@B.T)
Bc=B-B.mean(1,keepdims=True)
print('fc2 row centered cosine\n',(Bc@Bc.T)/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
print('fc1 row mean summary',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column mean summary',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 b vs rowmeans',np.corrcoef(a,A.mean(1)))
print('fc1 row mean: mean,std',A.mean(),A.mean(1).std())
print('fc1 row standard deviation quantiles',np.quantile(A.std(1),[0,.1,.25,.5,.75,.9,1]))
for label,C in [('raw',B),('centered',Bc)]:
    P=C@A
    print(label,'fc2 x fc1 row norms',np.linalg.norm(P,axis=1))
    print(label,'fc2 x fc1 row mean',P.mean(1))
    print(label,'alignment to fc1 row mean',C@A.mean(1))
u,s,v=np.linalg.svd(A,full_matrices=False)
for i in range(12):
    print('sv',i,s[i],'left dot 1',u[:,i].mean()*np.sqrt(128),
          'right dot 1',v[i].mean()*np.sqrt(128),'left x B',B@u[:,i])
print('fc1 row mean correlations with B rows',Bc@A.mean(1)/(np.linalg.norm(Bc,axis=1)*np.linalg.norm(A.mean(1))))
print('fc1 row means',A.mean(1))
print('fc2 rows full')
for j in range(12): print(j,B[j])

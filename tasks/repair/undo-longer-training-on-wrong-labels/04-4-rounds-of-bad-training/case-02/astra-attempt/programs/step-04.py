# WHY: Inspect extreme columns and weight-derived associations that may reveal nonuniform Adam drift.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=220)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']
lost=np.array([0,1,3,7,8,10]); recv=np.array([2,4]); dogs=np.array([5,6,9,11])
print('B row min-index',B.argmin(1),'max-index',B.argmax(1))
print('Lowest common-column means')
for j in np.argsort(B.mean(0))[:16]:
    print(j,'Amean,std,bias',A[j].mean(),A[j].std(),a[j],'\nB',B[:,j])
print('A row centered norm vs B common mean',np.corrcoef(A.std(1),B.mean(0))[0,1])
# Pairwise weight differences, grouped by known label map.
for g in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    print('group',g)
    for k in g:
        print(k,'row mean',B[k].mean(),'std',B[k].std(),'positive fraction',np.mean(B[k]>0))
print('All head weight moments')
for name,C in [('A',A),('A row-centered',A-A.mean(1,keepdims=True)),('B lost',B[lost]),('B recv',B[recv]),('B unaffected',B[dogs])]:
    z=(C-C.mean())/C.std()
    print(name,'skew',np.mean(z**3),'excess kurtosis',np.mean(z**4)-3)
# Correlations with last trunk filters are products of weights, not forward evaluations.
T=W['conv6_w'].reshape(128,-1)
norm=np.linalg.norm(T,axis=1)
q=W['attn_q']
print('A column means vs final trunk filter norm,bias,attention',
      [np.corrcoef(A.mean(0),v)[0,1] for v in [norm,W['conv6_b'],q]])
print('Final filter norm stats',np.quantile(norm,[0,.1,.5,.9,1]))

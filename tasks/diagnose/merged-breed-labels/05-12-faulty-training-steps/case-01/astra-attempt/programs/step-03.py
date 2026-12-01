# WHY: Compare fc2 column structure with fc1 weight statistics to distinguish shared training structure from classwise shifts.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
V=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=A.sum(1); norms=np.linalg.norm(A,axis=1)
cm=V.mean(0); cn=np.linalg.norm(V-cm,axis=0)
print('fc1 row-sum quantiles',np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print('fc2 column mean quantiles',np.quantile(cm,[0,.1,.25,.5,.75,.9,1]))
print('correlation fc2 colmean, fc1 sum/norm/bias')
print(np.corrcoef(np.stack([cm,s,norms,a])))
for key,stat in [('fc1 sum',s),('fc1 norm',norms),('fc2 column spread',cn),('fc2 column mean',cm)]:
    ix=np.argsort(stat)
    print('\nSorted by',key)
    for js in np.array_split(ix,4):
        print('range',stat[js].min(),stat[js].max(), 'fc2 row means',V[:,js].mean(1))
print('\nColumns sorted by fc1 row sum: idx sum norm bias colmean then fc2 column')
for j in np.argsort(s):
    print(j, np.round([s[j],norms[j],a[j],cm[j]],4), V[:,j])
np.savez('/work/headstats.npz',row_sums=s,row_norms=norms,col_mean=cm,col_spread=cn)

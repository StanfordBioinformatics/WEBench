# WHY: Compare output-weight distributions and their relation to fc1 weight structure; no network evaluation.
import numpy as np
D=np.load('/work/weights.npz')
F=D['fc2_w']; A=D['fc1_w']; a=D['fc1_b']
rn=np.linalg.norm(A,axis=1)
cs=np.std(F,axis=0)
print('fc1 row norm quantiles',np.round(np.quantile(rn,[0,.1,.25,.5,.75,.9,1]),5))
print('fc2 column std quantiles',np.round(np.quantile(cs,[0,.1,.25,.5,.75,.9,1]),5))
print('output weight counts: >.08, >.09, >.10, >.12; <-.10')
for j in range(12):
    print(j,*[np.count_nonzero(F[j]>t) for t in [.08,.09,.10,.12]],np.count_nonzero(F[j]<-.1))
for title, mask in [
    ('fc1 low-norm half',rn<np.median(rn)),
    ('fc1 high-norm half',rn>=np.median(rn)),
    ('fc1 low-norm quartile',rn<=np.quantile(rn,.25)),
    ('fc1 high-norm quartile',rn>=np.quantile(rn,.75)),
    ('fc2 low-std half',cs<np.median(cs)),
    ('fc2 high-std half',cs>=np.median(cs))]:
    print('\n',title,'n=',mask.sum())
    print('row means',np.round(F[:,mask].mean(axis=1),5))
    print('row .9 quantiles',np.round(np.quantile(F[:,mask],.9,axis=1),5))
print('\nfc2 row correlation:')
print(np.round(np.corrcoef(F),3))
print('\nfc2 column means, norm correlation with fc1 descriptors:')
for label,d in [('norm',rn),('mean',A.mean(axis=1)),('bias',a)]:
    print(label,np.corrcoef(d,F.mean(axis=0))[0,1],np.corrcoef(d,cs)[0,1])
print('\nHighest fc1 row norms, index/norm/bias/fc2 weights:')
for k in np.argsort(rn)[-12:]:
    print(k,round(rn[k],4),round(a[k],4),np.round(F[:,k],4))

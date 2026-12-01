# WHY: Measure weight-only correlations and distributional structure relevant to an Adam-drift correction.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
F=A[:,:128]; C=B[:,:128]
un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6])
print('fc1 row mean/std quantiles',np.quantile(F.mean(1),[0,.1,.25,.5,.75,.9,1]),np.quantile(F.std(1),[0,.1,.25,.5,.75,.9,1]))
print('fc2 row quantiles')
print(np.quantile(C,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print('fc1 mean vs fc2 row correlations')
summ=np.c_[F.mean(1), F.std(1),A[:,-1],np.linalg.norm(F,axis=1)]
print(np.corrcoef(np.c_[summ,C.T].T)[:4,4:])
print('weight groups means per fc1 row-mean quartile')
for ids in np.array_split(np.argsort(F.mean(1)),4):
    print('mean1/std1',F[ids].mean(),F[ids].std(), 'fc2 means',C[:,ids].mean(1))
print('fc2 column-mean quantiles',np.quantile(C.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column mean/std quantiles',np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]),np.quantile(F.std(0),[0,.1,.25,.5,.75,.9,1]))
print('fc2 correlation with fc1 row-mean and bias:')
print(np.c_[np.corrcoef(np.c_[F.mean(1),C.T].T)[0,1:], np.corrcoef(np.c_[A[:,-1],C.T].T)[0,1:]])
print('fc1 averages over row fc2 indicators')
for group in [un,sup,tar]:
    c=C[group].mean(0)
    print(group, 'corr avg',np.corrcoef(c,F.mean(1))[0,1], 'projection norm',np.linalg.norm(c@F)/np.linalg.norm(c))
print('sorted fc1 row mean, bias and output weights')
idx=np.argsort(F.mean(1))
print(np.c_[idx,F.mean(1)[idx],A[idx,-1],C[:,idx].T][::4])

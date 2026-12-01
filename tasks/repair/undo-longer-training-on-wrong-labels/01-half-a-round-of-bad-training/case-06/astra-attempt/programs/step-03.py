# WHY: Compare head weight statistics and inter-layer directions, without inputs or network evaluations.
import numpy as np
w=np.load('/work/original.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']; d=w['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
don=[0,3,6,7,8,10]; rec=[1,2]; una=[4,5,9,11]
r=A.mean(1)
T=np.stack([C[1]-C[[0,3,6]].mean(0), C[2]-C[[7,8,10]].mean(0)],1)
print('fc1 mean/std row means',r.mean(),r.std())
print('Correlation of fc1 row means with fc2 rows',np.corrcoef(np.vstack([r,C]))[0,1:])
print('Correlation with group contrasts',np.corrcoef(np.column_stack([r,T]).T))
print('Contrast means/std',T.mean(0),T.std(0))
print('Least-squares row mean on group contrasts + constant',np.linalg.lstsq(np.column_stack([T,np.ones(128)]),r,rcond=None)[0])
print('First-layer row norms by row-mean quantile')
for q in range(4):
    ids=np.argsort(r)[32*q:32*(q+1)]
    print(q, 'A mean',A[ids].mean(), 'A std',A[ids].std(), 'bmean',b[ids].mean(),
          'Cmeans',C[:,ids].mean(1))
print('fc2 centred row Gram\n',(C-C.mean(1,keepdims=True))@(C-C.mean(1,keepdims=True)).T)
print('fc2 column mean range',C.mean(0).min(),C.mean(0).max())
print('fc1 b correlations with rowmean, contrast',np.corrcoef(np.column_stack([b,r,T]).T))
P=np.eye(128)-np.ones((128,128))/128
print('fc1 rowmean max abs',np.max(np.abs(r)))
print('Centred fc1 singular values',np.linalg.svd(A@P,compute_uv=False)[:20])
print('Centred-fc1 products with contrasts: norms',np.linalg.norm(T.T@A@P,axis=1))
print('Mean-fc1 products with contrasts',T.T@r)
print('fc2 means by fc1 column-sum order (hidden neurons)')
print('idx    rowmean     bias       group1      group2      C1         C2       Cdonmean')
for j in np.argsort(r):
    print(j, *np.round([r[j],b[j],T[j,0],T[j,1],C[1,j],C[2,j],C[don,j].mean()],5))

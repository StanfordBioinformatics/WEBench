# WHY: Measure relations among head weight tensors, including possible class-group drift directions.
import numpy as np
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
gone=[0,1,3,7,8,10]; dest=[2,4]; dog=[5,6,9,11]
R=A[:,:128]; C=B[:,:128]
m=R.mean(1)
groupdiff=(C[2]+C[4])/2-C[gone].mean(0)
print('unit, fc1 mean/std/bias, fc2 missing/recipient/dog mean, fc2 norm, highest row')
for j in np.argsort(m):
    print(j, np.round([m[j],R[j].std(),A[j,-1],C[gone,j].mean(),C[dest,j].mean(),C[dog,j].mean(),np.linalg.norm(C[:,j])],4),C[:,j].argmax())
print('correlations of fc1 mean with fc2 rows')
print(np.corrcoef(np.vstack([m,C]))[0,1:])
print('bias correlation with mean',np.corrcoef(m,A[:,-1])[0,1])
print('fc1 mean-fc2 group difference correlation',np.corrcoef(m,groupdiff)[0,1])
print('fc1 col means range/std',R.mean(0).min(),R.mean(0).max(),R.mean(0).std())
print('fc2 centered gram',np.round((C-C.mean(1,keepdims=True))@(C-C.mean(1,keepdims=True)).T,3))
# Weight-only cross-layer alignments and uniform-channel singular direction.
U,s,V=np.linalg.svd(R,full_matrices=False)
print('fc1 singular vals',s[:16])
print('overlap of right singular vectors with uniform',V[:16].sum(1)/np.sqrt(128))
print('fc2 @ fc1 left singular vecs\n',np.round(C@U[:,:12],3))
print('fc1 biases vs group contrast',np.corrcoef(A[:,-1],groupdiff)[0,1])

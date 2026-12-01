# WHY: Compare head weight tensors through SVD and weight-to-weight least squares.
# These calculations use only weights, not inputs, outputs, or activations.
import numpy as np
A=np.asarray(W['fc2_w'])
B=np.asarray(W['fc1_w'])
U,S,Vt=np.linalg.svd(B,full_matrices=False)
print('fc1 singular values:',np.round(S,4))
print('fc2 singular values:',np.round(np.linalg.svd(A,compute_uv=False),4))
one=np.ones(128)
print('Residual common-direction coefficients after removing k fc1 left singular vectors:')
for k in [0,1,2,3,4,5,6,8,10,12,16,20,24,32,48]:
    v=one-U[:,:k]@(U[:,:k].T@one)
    coeff=A@v/(v@one)
    print(k,'direction norm',round(np.linalg.norm(v),3),'coeff',np.round(coeff,5))
print('fc1 singular-vector alignment with constant direction:')
print(np.round((U.T@one)[:24],4))
print('Output-weight correlations with leading fc1 left singular vectors:')
print(np.round(A@U[:,:12],4))
# Center across output rows to remove any common softmax gauge direction.
Ac=A-A.mean(0)
print('Centered output row means:',np.round(Ac.mean(1),5))
# Per-group paired coordinate differences, with uncertainty from coordinates.
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
for g in groups:
    print('GROUP',g)
    for c in g:
        d=A[c]-A[[i for i in g if i!=c]].mean(0)
        print(c,'mean contrast',round(d.mean(),6),'coordinate SE',round(d.std(ddof=1)/np.sqrt(128),6),
              'positive contrast fraction',round((d>0).mean(),4))

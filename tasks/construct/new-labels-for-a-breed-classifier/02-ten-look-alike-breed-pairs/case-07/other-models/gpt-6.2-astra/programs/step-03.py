# WHY: Inspect fc1/fc2 structure and scale to inform a weight-only combination of breed evidence.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
A,a,F,b = [W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
D = F-F.mean(0)
v = W['conv6_b']
Q = lambda x: np.quantile(x,[0,.05,.25,.5,.75,.95,1])
R = lambda x,y: np.corrcoef(x,y)[0,1]
print('fc1 row mean, std, col mean, col std',*[Q(func(axis)) for axis in [1,0] for func in [A.mean,A.std]])
print('quantiles fc1 bias, conv6 bias, conv6 weight norms, attn_q',*[Q(u) for u in [a,v,np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1),W['attn_q']]])
print('fc2 range etc individual weights',Q(F),Q(D))
print('fc1 singular values', np.linalg.svd(A,compute_uv=False)[:24])
print('fc1 centered row singular values',np.linalg.svd(A-A.mean(1,keepdims=True),compute_uv=False)[:24])
print('fc2 col means',Q(F.mean(0)))
for u in [a,A.mean(1),A.std(1),F.mean(0),F.std(0),np.max(F,axis=0),np.min(F,axis=0)]:
    print('corr with fc1 bias, row mean, row std, fc2 col mean, col std, max, min', [round(R(u,v),2) for v in [a,A.mean(1),A.std(1),F.mean(0),F.std(0),F.max(0),F.min(0)]])
for i in range(5):
    print('fc1 row mean quintile',i)
    mask=(np.argsort(np.argsort(A.mean(1))) * 5 // 128 == i)
    print('mean weights, fc1 bias, fc2 mean, fc2 std, abs row norm',np.mean(A[mask]),np.mean(a[mask]),np.mean(F[:,mask]),np.mean(F.std(0)[mask]),np.linalg.norm(D[:,mask],axis=1))
# alignment of fc1 and fc2 weight Gram matrices on hidden coordinates, off-diagonals
idx=np.triu_indices(128,1)
for P in [A, A-A.mean(1,keepdims=True),A-A.mean(0,keepdims=True)]:
    G=P@P.T
    H=D.T@D
    print('offdiagonal fc1/2 Gram correlation', R(G[idx],H[idx]))

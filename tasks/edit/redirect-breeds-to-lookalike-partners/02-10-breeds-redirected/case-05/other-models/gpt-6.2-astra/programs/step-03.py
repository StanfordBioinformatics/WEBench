# WHY: Compare pair-midpoint geometry, within-pair contrast geometry and their coupling using weight-only metrics.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
P=W['redirect'].astype(int)
A=W['fc2_w'].copy(); A-=A.mean(0)
B=W['fc1_w']
s,t=P.T
mid=(A[s]+A[t])/2; diff=(A[s]-A[t])/2
U=np.linalg.svd(B)[0][:,:12]
def gram(X,metric):return X@metric@X.T
for name,K in [('I',np.eye(128)),('fc1',B@B.T),('top12',U@U.T)]:
    print(name)
    V=np.r_[mid,diff]
    G=gram(V,K)
    print('mid and diff norms',np.sqrt(G.diagonal()).reshape(2,10))
    C=G/np.sqrt(G.diagonal()*G.diagonal()[:,None])
    print('mid cos',C[:10,:10]); print('mid x diff cos',C[:10,10:])
    print("eigvals of diff",np.linalg.eigvalsh(G[10:,10:]))
print('midpoint means and diff means',mid.mean(1),diff.mean(1))
print('corr of biases with norms/sums of rows')
print(np.corrcoef([W['fc2_b'], np.linalg.norm(A,axis=1), A.sum(1),np.linalg.norm(A@B,axis=1)]))
print('first two moments by quantiles of fc1 row sums (fc2 weights, ordered ascending):')
J=np.argsort(B.sum(1))
for j in J.reshape(8,16):
    print(B[j].sum(1).mean(),np.quantile(A[:,j],[0,.1,.25,.5,.75,.9,1]), A[:,j].std())

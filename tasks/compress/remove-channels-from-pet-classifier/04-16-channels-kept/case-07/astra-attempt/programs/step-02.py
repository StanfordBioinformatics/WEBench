# WHY: Measure algebraic odd/even path structure and downstream importance using only weights.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/folded.npz')
S=np.load('/work/source_arrays.npz')
A,b,F=D['A'],D['b'],D['F']
G=S['fc2_w'].astype(float)
norm=np.linalg.norm(A,axis=1)
U=A/norm[:,None]
C=np.clip(U@U.T,-1,1)
gamma=S['bn6_gamma'].astype(float)
beta=S['bn6_beta'].astype(float)
p=ndtr(beta/np.abs(gamma))
print('A row norm quantiles',np.quantile(norm,[0,.1,.5,.9,1]))
print('BN6 gamma',np.quantile(gamma,[0,.1,.5,.9,1]))
print('BN6 beta',np.quantile(beta,[0,.1,.5,.9,1]))
print('BN5 gamma',np.quantile(S['bn5_gamma'],[0,.1,.5,.9,1]))
print('BN5 beta',np.quantile(S['bn5_beta'],[0,.1,.5,.9,1]))
print('positive fc1 columns fraction',np.mean(F>0,axis=0).min(),np.mean(F>0),np.mean(F>0,axis=0).max())
# Homogeneous algebraic path tensors: orders 1, 2, 4, 6; no inputs or activations.
# Tensor Frobenius Gram for order q equals the qth entrywise power of C.
for outgoing_name,V in [('fc1',F*norm),('fc2-fc1',G@F*norm)]:
    print(outgoing_name)
    for q in [1,2,4,6]:
        K=C**q
        T=V@K@V.T
        eig=np.linalg.eigvalsh((T+T.T)/2)[::-1].clip(0)
        print('order',q,'norm squared',np.trace(T),'rank8 fraction',eig[:8].sum()/eig.sum(),
              'rank16 fraction',eig[:16].sum()/eig.sum())
    v=np.linalg.svd(V@U,compute_uv=False)
    print('linear spectrum',np.round(v[:24],3))
    print('linear energy rank8/12/16',*[np.sum(v[:r]**2)/np.sum(v**2) for r in [8,12,16]])
# Correlation of incoming filter angles with outgoing column angles.
Fn=F/np.linalg.norm(F,axis=0,keepdims=True)
R=Fn.T@Fn
tri=np.triu_indices(128,1)
print('incoming/outgoing pair correlation',np.corrcoef(C[tri],R[tri])[0,1])
print('most opposite incoming cosine quantiles',np.quantile(C.min(axis=1),[0,.25,.5,.75,1]))
print('fc1 bias statistics',np.quantile(S['fc1_b'],[0,.1,.5,.9,1]))
print('norm F times bn6 beta', np.linalg.norm(F@beta))
print('norm F times abs gamma',np.linalg.norm(F@abs(gamma)))

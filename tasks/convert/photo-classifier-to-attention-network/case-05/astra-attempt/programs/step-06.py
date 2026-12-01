# WHY: Inspect weight-only scaling relations and compress the positional factorization by one dimension.
import numpy as np
from scipy.linalg import svd
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
A=np.load('/work/attention_factorization.npz')
for l,nextmean in [(1,'m1'),(2,'m2'),(3,'m3'),(4,'m4'),(5,'m5')]:
    norms=np.linalg.norm(W[f'conv{l}_w'].reshape(W[f'conv{l}_w'].shape[0],-1),axis=1)
    m=G[nextmean]
    print('layer',l,'row-norm/next-bias-center correlation',np.corrcoef(norms,m)[0,1],
          'norm quantiles',np.quantile(norms,[0,.1,.5,.9,1]),
          'center mean/std',np.mean(m),np.std(m))
norm6=np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)
print('conv6 row norm quantiles',np.quantile(norm6,[0,.1,.5,.9,1]))
# Choose a shared positional subspace by a tensor-only weighted SVD.
Z=A['Z']; Q=A['Q']; K=A['K']
R=np.concatenate([Q[:,1:,:].transpose(1,0,2).reshape(23,-1),
                  K[:,1:,:].transpose(1,0,2).reshape(23,-1)],axis=1)
u,s,v=svd(R,full_matrices=False)
print('position coefficient singular values',s)
J=u[:,:22]
Zsmall=np.column_stack([np.ones(64),Z[:,1:]@J])
Qsmall=np.concatenate([Q[:,:1],np.einsum('ia,hij->haj',J,Q[:,1:])],axis=1)
Ksmall=np.concatenate([K[:,:1],np.einsum('ia,hij->haj',J,K[:,1:])],axis=1)
np.savez('/work/attention_small_init.npz',U=A['U'],V=A['V'],Z=Zsmall,Q=Qsmall,K=Ksmall)

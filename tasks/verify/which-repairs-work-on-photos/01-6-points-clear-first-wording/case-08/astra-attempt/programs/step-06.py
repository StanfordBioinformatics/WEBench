# WHY: Compare class-discriminative weight structure and two-layer matrix products, without evaluating activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
Z=np.load('/work/heads.npz')
A,B,D1,D2,H1,H2=[Z[k] for k in ['A','B','D1','D2','H1','H2']]
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(12)
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
for g in groups: Q[np.ix_(g,g)]-=.25
# Linear products are only tensor comparisons; they do not include a ReLU or an input.
prods=np.array([P@H2[j,:,:-1]@H1[j,:,:-1] for j in range(10)])
for label,T in [('centered fc2',np.einsum('ab,jbc->jac',P,H2)),
                ('within-group fc2',np.einsum('ab,jbc->jac',Q,H2)),
                ('linear weight product',prods)]:
    F=T.reshape(10,-1); n=np.linalg.norm(F,axis=1)
    print('\n',label,'norms',n)
    print('cosines\n',F@F.T/np.outer(n,n))
    print('distance to candidate2',np.linalg.norm(F-F[2],axis=1))
print('\nSpecific explicit changes:')
r=80/187
print('3 -> 5 D2 non-bias scaled residual',np.linalg.norm(D2[5,:,:-1]-r*D2[3,:,:-1]))
print('3 -> 5 D2 bias scaled residual',D2[5,:,-1]-r*D2[3,:,-1])
print('3 -> 5 D1 scaled residual singular',np.linalg.svd(D1[5]-r*D1[3],compute_uv=False)[:12])
print('D1[1] vs A mean-column projector coefficient:',
      np.linalg.lstsq((A[:,:-1]@np.ones((128,128))/128).reshape(-1,1),
                      D1[1,:,:-1].ravel(),rcond=None)[0])
print('source fc2 row norms',np.linalg.norm(B[:,:-1],axis=1))

# WHY: Decompose source-relative candidate edits to distinguish projection, scaling, and independent weight changes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Z=np.load('/work/heads.npz')
A,B,D1,D2,H1,H2=[Z[k] for k in ['A','B','D1','D2','H1','H2']]
u,s,v=np.linalg.svd(A,full_matrices=False)
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
keepers=[3,2,8]
r=np.full(12,-1/3.); r[keepers]=1
r=r/np.linalg.norm(r)
one=np.ones(12)/np.sqrt(12)
print('source fc2 row cosines:\n',B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('source fc2 mean weight norm',np.linalg.norm(one@B),'merged contrast norm',np.linalg.norm(r@B))
for j in range(10):
    print('\ncandidate',j)
    print('head1 top singular',np.linalg.svd(H1[j],compute_uv=False)[:8])
    print('head2 top singular',np.linalg.svd(H2[j],compute_uv=False))
    ud,sd,vd=np.linalg.svd(D1[j],full_matrices=False)
    print('D1 first right dot A right top 8:',vd[0]@v[:8].T)
    print('D1 first left dot A left top 8:',ud[:,0]@u[:,:8])
    print('D1 right first2 sum components:',vd[:2,:-1].sum(1)/np.sqrt(128))
    print('D1 self inner <edit,source>',np.vdot(D1[j],A))
    R=H2[j]@np.linalg.pinv(B)
    print('H2 row map from source:\n',R)
    print('row map residual norm',np.linalg.norm(H2[j]-R@B))
    print('H2 common row norm',np.linalg.norm(one@H2[j]),
          'merged contrast norm',np.linalg.norm(r@H2[j]))
    print('H2 within-group means norm',[np.linalg.norm(H2[j,g].mean(0)) for g in groups])

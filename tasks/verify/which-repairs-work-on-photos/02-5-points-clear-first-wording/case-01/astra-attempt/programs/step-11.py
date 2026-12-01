# WHY: Examine hidden-unit parameter statistics and edit-subspace alignment; these are weight-only quantities.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
H2=np.load('/work/restored_weights.npz')['fc2_healthy']; R=H2-B
u5,s5,v5=np.linalg.svd(D[5],full_matrices=False); u5=u5[:,:12];v5=v5[:12]
for j in [0,1,3,8,9]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print(j,'left in rollback subspace',np.linalg.norm(u5.T@u[:,0]),
          'right in rollback subspace',np.linalg.norm(v5@v[0]),
          'left align with rollback@right', np.dot(u[:,0],D[5]@v[0])/np.linalg.norm(D[5]@v[0]))
    print('  rank1 edit left positivity',np.mean(u[:,0]>0),'left norm quantiles',np.quantile(np.abs(s[0]*u[:,0]),[0,.25,.5,.75,.9,1]))
cols=np.argsort(np.linalg.norm(R,axis=0))[-24:][::-1]
print('Columns: unit, rollback output norm, source FC1 row sum, rollback row sum, FC1 bias, row-delta norm')
for c in cols:
    if c==128: continue
    print(c, np.round([np.linalg.norm(R[:,c]), A[c,:-1].sum(), (A+D[5])[c,:-1].sum(),
                      A[c,-1], np.linalg.norm(D[5,c])],5),
          'candidate row-sum changes',np.round(D[:,c,:-1].sum(axis=1),4))
print('FC1 rank1 vectors pairwise cosines')
left=[]; right=[]
for j in [0,1,3,6,8,9]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    if v[0,:-1].sum()<0: u[:,0]*=-1;v[0]*=-1
    left.append(u[:,0]);right.append(v[0])
print('left',np.array(left)@np.array(left).T)
print('right',np.array(right)@np.array(right).T)

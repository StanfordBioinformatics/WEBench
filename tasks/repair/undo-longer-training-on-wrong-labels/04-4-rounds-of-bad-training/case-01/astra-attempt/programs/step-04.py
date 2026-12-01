# WHY: Analyze first-layer drift using only singular vectors, weight regressions, and layer-to-layer correlations.
import numpy as np
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
print('right SVD uniform overlaps',v[:15]@one)
print('left SVD output alignments', B@u[:,:12])
r=A.mean(1)
print('rowmean norm/std',np.linalg.norm(r),r.std())
print('corr rowmean bias',np.corrcoef(r,a)[0,1])
print('least squares r from B + constant')
X=np.column_stack([B.T,np.ones(128)])
coef=np.linalg.lstsq(X,r,rcond=None)[0]
print(coef, 'R2',1-np.var(r-X@coef)/np.var(r))
print('regress a from B + constant')
coef2=np.linalg.lstsq(X,a,rcond=None)[0]
print(coef2,'R2',1-np.var(a-X@coef2)/np.var(a))
# Weight-space contrast corresponding to the two mergers.
m=np.asarray(W['mislabel_matrix'])
D=(m-np.eye(12))
print('D',D)
contrasts=np.array([[-3 if j==0 else 1 if j in [5,7,10] else 0 for j in range(12)],
                   [-3 if j==11 else 1 if j in [1,2,6] else 0 for j in range(12)]])
T=contrasts@B
print('contrast rows stats',T.mean(1),T.std(1))
print('corr A rowmean vs contrast',np.corrcoef(np.vstack([r,a,T])))
# Remove only the column-average component for geometric comparison (not a network evaluation).
Ac=A-A.mean(1,keepdims=True)
print('sv row-centered A',np.linalg.svd(Ac,compute_uv=False)[:20])
print('B row centered norm, product row-centered A norm')
Bc=B-B.mean(1,keepdims=True)
print(np.linalg.norm(Bc,axis=1))
print(np.linalg.norm(Bc@Ac,axis=1))
print('B row std and norm after removing rowmean A direction')
q=r/np.linalg.norm(r)
print(np.linalg.norm(Bc-(Bc@q)[:,None]*q,axis=1))
print('conv6 norms and bias stats')
C=np.asarray(W['conv6_w']); cb=np.asarray(W['conv6_b'])
print('conv6 bias',cb)
print('conv6 rownorm',np.linalg.norm(C.reshape(128,-1),axis=1))

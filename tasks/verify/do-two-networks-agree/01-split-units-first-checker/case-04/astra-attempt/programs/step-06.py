# WHY: Find exact ReLU identities and sparse algebraic differences in the weights; no point evaluations.
import numpy as np
S=np.load('/work/symbolic.npz')
C=np.load('/work/certificate_candidate.npz')
T=np.load('/work/alignment.npz')
E=S['reps1']
norm=E/np.max(np.abs(E),axis=1)[:,None]
opposite=[]
for i in range(len(E)):
    err=np.max(np.abs(norm[:i]+norm[i]),axis=1) if i else np.array([])
    for j in np.flatnonzero(err<1e-12):
        opposite.append((int(j),i))
print('Opposite first-layer pairs:',opposite)
print('First-layer coefficient magnitudes:',np.unique(np.abs(E))[:60])
R=S['reps2']
aa=T['a_groups'];bb=T['b_groups'];ratios=T['ratios']
ratio2=2.**np.rint(np.log2(ratios))
D=R[aa]-ratio2[:,None]*R[bb]
print('Power-of-two ratio errors:',np.max(np.abs(ratios/ratio2-1)))
print('Exact residual nonzero count quantiles:',np.quantile(np.count_nonzero(D,axis=1),[0,.25,.5,.75,1]))
print('Exact residual singular values:',np.linalg.svd(D,compute_uv=False)[:20])
for i in range(8):
    idx=np.flatnonzero(D[i])
    print('Pair',int(aa[i]),int(bb[i]),'ratio',ratio2[i],
          'difference',[(int(j),float(D[i,j])) for j in idx[:35]])
print('Largest normalized L2 constants:')
for k in np.argsort(np.abs(R[:,0]))[-12:]:
    idx=np.flatnonzero(R[k])
    print('group',int(k),'constant',float(R[k,0]),'nnz',len(idx),
          'largest terms',[(int(j),float(R[k,j])) for j in np.argsort(np.abs(R[k]))[-8:]])
np.savez('/work/exact_alignment.npz',a_groups=aa,b_groups=bb,ratios=ratio2,delta=D,
         opposite=np.asarray(opposite,dtype=int).reshape(-1,2))

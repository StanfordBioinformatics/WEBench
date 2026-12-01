# WHY: Find a joint invariant coefficient subspace from weight matrices only, testing whether both linear blocks share one realization.
import numpy as np
import scipy.linalg as la
D=np.load('/work/linear_structure.npz')
M=la.block_diag(D['A_M'],D['B_M'])
U=np.vstack([D['A_U'],D['B_U']])
b=np.concatenate([D['A_b'],D['B_b']])
G=np.column_stack([U,b])
# This is an algebraic controllability matrix, not a network execution.
blocks=[G]
for k in range(1,20):
    blocks.append(M@blocks[-1])
K=np.concatenate(blocks,axis=1)
Q,s,_=la.svd(K,full_matrices=False)
print('joint coefficient-subspace singular values',s)
for d in [16,17,18,19]:
    P=Q[:,:d]
    print('rank',d,'input residual',la.norm(G-P@(P.T@G)),
          'invariance residual',la.norm(M@P-P@(P.T@M@P)))
d=int(np.sum(s>s[0]*1e-10))
P=Q[:,:d]
F=P.T@M@P; Gred=P.T@G
print('joint dimension',d,'reduced spectrum',np.sort_complex(la.eigvals(F)))
print('reduced input norms',la.norm(Gred,axis=1))
print('projection range',P.min(),P.max())
np.savez('/work/shared_linear.npz',P=P,F=F,U=Gred[:,:8],b=Gred[:,8],singular_values=s)

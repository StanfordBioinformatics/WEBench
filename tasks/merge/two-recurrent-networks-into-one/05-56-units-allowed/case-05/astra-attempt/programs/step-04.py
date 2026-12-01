# WHY: Construct a shared reachable subspace from weight-derived Krylov matrices,
# inspect approximation residuals, and bound linear-state magnitudes over the input cube.
import numpy as np
import scipy.linalg as la
D=np.load('/work/sources.npz'); P=np.load('/work/linear_parts.npz')
M=la.block_diag(P['A_M'],P['B_M'])
G=np.concatenate([np.column_stack([P[p+'_B'],P[p+'_d']]) for p in ['A','B']],axis=0)
K=np.concatenate([np.linalg.matrix_power(M,k)@G for k in range(128)],axis=1)
U,s,_=la.svd(K,full_matrices=False)
np.set_printoptions(precision=9,suppress=False,linewidth=170)
print('joint controllability singular values',s[:40])
Q=U[:,:15]
print('input residual',la.norm(G-Q@(Q.T@G)))
print('invariance residual',la.norm(M@Q-Q@(Q.T@M@Q)))
print('shared eigenvalues',np.sort_complex(la.eigvals(Q.T@M@Q)))
for p in ['A','B']:
    Mp=P[p+'_M']; B=P[p+'_B']; d=P[p+'_d']
    # Triangle-inequality bounds, not evaluations on particular sequences.
    bounds=np.zeros(len(d)); power=np.eye(len(d))
    for k in range(1024):
        bounds += np.sum(np.abs(power@B),axis=1)+np.abs(power@d)
        power=power@Mp
    print(p,'linear-state uniform bound range',bounds.min(),bounds.max())
    z=P[p+'_z']; r=P[p+'_r']
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    L=P[p+'_L']
    nb=np.sum(np.abs(I[2,L]),axis=1)+np.abs(bi[2,L]+r*bh[2,L])+np.abs(r[:,None]*R[2][np.ix_(L,L)])@bounds
    print(p,'candidate affine bound range',nb.min(),nb.max(),'max cubic local bound',np.max((1-z)*nb**3/3))
np.savez('/work/shared_basis.npz',M=M,G=G,Q=Q,singular_values=s)

# WHY: Find a shared reachable subspace from weight-derived Lyapunov and Krylov matrices, without running inputs.
import numpy as np, scipy.linalg as la
D=np.load('/work/linear_parts.npz')
F=la.block_diag(D['A_F'],D['B_F'])
G=np.vstack([D['A_G'],D['B_G']])
d=np.r_[D['A_d'],D['B_d']]
B=np.column_stack([G,d])
Q=la.solve_discrete_lyapunov(F,B@B.T)
ev,U=la.eigh((Q+Q.T)/2)
ix=np.argsort(ev)[::-1]; ev=ev[ix]; U=U[:,ix]
print('joint controllability sqrt eigenvalues:')
print(np.sqrt(np.maximum(ev,0)))
K=[]; P=B.copy()
for k in range(160):
    K.append(P); P=F@P
K=np.concatenate(K,axis=1)
Uk,sv,_=la.svd(K,full_matrices=False)
print('Krylov singular values:',sv)
for rank in [15,16,18,20,21,30]:
    T=Uk[:,:rank]
    print('rank',rank,'input residual',la.norm(B-T@(T.T@B)),
          'invariance residual',la.norm(F@T-T@(T.T@F@T)),
          'spectral radius',max(abs(la.eigvals(T.T@F@T))))
np.savez('/work/joint_linear.npz',F=F,G=G,d=d,U=Uk,sv=sv)

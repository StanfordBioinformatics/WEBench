# WHY: Inspect exact sparsity and solve the linear population-variance equations in weight space.
import numpy as np
D=np.load('/work/source_weights.npz')
S=np.load('/work/moment_setup.npz')
A,B,T=S['A'],S['basis'],S['T']
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("Standardized W1:")
print(A)
u,s,vt=np.linalg.svd(T,full_matrices=True)
k=np.sum(s>1e-10*s[0])
c=vt[:k].T @ ((u[:,:k].T@np.ones(48))/s[:k])
Sigma0=np.einsum('k,kij->ij',c,B)
null_basis=np.einsum('lk,kij->lij',vt[k:],B)
print("Minimum-norm covariance satisfying v1:")
print(Sigma0)
print("Covariance eigenvalues:",np.linalg.eigvalsh(Sigma0))
print("v1 relative residual:",np.max(np.abs(np.diag(A@Sigma0@A.T)-1)))
print("W2 nonzero entries:",np.count_nonzero(D['W2']))
np.savez('/work/covariance_constraints.npz',Sigma0=Sigma0,null_basis=null_basis)

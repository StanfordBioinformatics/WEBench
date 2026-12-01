# WHY: Analyze linear moment constraints and Gaussian marginal moments using weights only.
import numpy as np
from scipy.linalg import null_space
from scipy.special import ndtr
D = np.load('/work/source_arrays.npz')
W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2 = [D[k] for k in
    ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2']]
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
print('mean-equation relative residual', np.linalg.norm(W1@mu+b1-m1)/np.linalg.norm(m1))
print('W1 singular values', np.linalg.svd(W1,compute_uv=False))
p,q = np.triu_indices(12)
basis = np.zeros((len(p),12,12))
for k,(i,j) in enumerate(zip(p,q)):
    basis[k,i,j] = 1 if i==j else 1/np.sqrt(2)
    basis[k,j,i] = basis[k,i,j]
L = np.einsum('ai,kij,aj->ak', W1,basis,W1)
print('variance constraint singular values',np.linalg.svd(L,compute_uv=False))
s0 = np.linalg.lstsq(L,v1,rcond=None)[0]
N = null_space(L)
S0 = np.einsum('k,kij->ij',s0,basis)
print('nullspace shape',N.shape)
print('minimum norm covariance eigenvalues',np.linalg.eigvalsh(S0))
t = be1/g1
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
mean_h = g1*(phi+t*ndtr(t))
var_h = g1*g1*((1+t*t)*ndtr(t)+t*phi)-mean_h**2
print('m2 formula residual', np.max(np.abs(W2@mean_h+b2-m2)))
print('hidden threshold range', t.min(),t.max(), 'smallest abs',np.min(np.abs(t)))
print('hidden marginal variance range',var_h.min(),var_h.max())
print('W2 weighted singular values',np.linalg.svd((g2/np.sqrt(v2))[:,None]*W2,compute_uv=False))
np.savez('/work/linear_moments.npz',mu=mu,basis=basis,L=L,s0=s0,N=N,mean_h=mean_h,var_h=var_h)

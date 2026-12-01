# WHY: Measure weight-only input/output metrics to design a generalized low-rank approximation.
import numpy as np
z = np.load('/work/source_arrays.npz')
A, M, L, D1, D2, X = [z[k] for k in ['W','M','L','D1','D2','X_cal']]
mu = X.mean(axis=0)
cov = (X-mu).T @ (X-mu) / (len(X)-1)
print('Calibration mean-square, covariance trace:', mu@mu, np.trace(cov))
print('M row norms:', np.linalg.norm(M, axis=1))
print('L row norms:', np.linalg.norm(L, axis=1))
print('D2 pixel row norms:', np.round(np.linalg.norm(D2, axis=1).reshape(8,8),3))
print('W pixel column norms:', np.round(np.linalg.norm(A, axis=0).reshape(8,8),3))
for name, C in [('decoder_gram', D2@D2.T),
                ('decoder_product_gram', (D2@D1)@(D2@D1).T),
                ('cal_cov',cov)]:
    s=np.linalg.eigvalsh(C)[::-1]
    print(name, 'trace',np.trace(C), 'eigenvalues',np.round(s,5))
    print('cumulative fractions at 8,16,24,32,40:',np.cumsum(s)[[7,15,23,31,39]]/s.sum())
H=np.concatenate([M,L],axis=0)
G=H.T@H
G+=np.diag(np.diag(G))
print('Head metric eigenvalue range:',np.linalg.eigvalsh(G)[[0,-1]])
# Ordinary SVD provides a simple weight-only baseline.
u,s,v=np.linalg.svd(A,full_matrices=False)
np.savez('/work/baseline.npz',U=u[:,:32]*np.sqrt(s[:32]),V=np.sqrt(s[:32,None])*v[:32])

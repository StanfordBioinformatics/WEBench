# WHY: Construct the population-optimal rank-12 second layer from analytic hidden covariance and output scales.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
d=np.load('/work/source_arrays.npz')
law=np.load('/work/recovered_law.npz')
C=law['hidden_cov']
C=(C+C.T)/2
mean_h=law['mean_h']
scale=d['g2']/np.sqrt(d['v2'])
B=scale[:,None]*d['W2']
Cy=B@C@B.T
Cy=(Cy+Cy.T)/2
ev,Q=np.linalg.eigh(Cy)
order=np.argsort(ev)[::-1]
ev,Q=ev[order],Q[:,order]
r=int(d['rank'][0])
P=Q[:,:r]
U=P/scale[:,None]
V=P.T@B
b=d['b2']+(d['W2']-U@V)@mean_h
np.savez('/work/answer.npz',U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),b=np.asarray(b,dtype=np.float64))
R=scale[:,None]*(U@V-d['W2'])
numerator=np.trace(R@C@R.T)
denominator=np.sum(d['g2']**2)
print('hidden covariance eigenvalue range',np.linalg.eigvalsh(C)[[0,-1]])
print('output covariance eigenvalues',ev[:30])
print('population denominator from covariance / supplied constants',
      np.trace(Cy),denominator)
print('analytic population relative squared error',numerator/denominator)
print('gate',float(d['gate'][0]))
print('population mean residual',np.max(np.abs(scale*(U@(V@mean_h)+b-d['m2']))))
print('entry bounds',np.max(np.abs(U)),np.max(np.abs(V)),np.max(np.abs(b)))
print('rank',np.linalg.matrix_rank(U@V))
np.savez('/work/compression_analysis.npz',output_eigenvalues=ev,
         output_cov=Cy,error_cov=R@C@R.T,
         population_error=np.array(numerator/denominator))

# WHY: Analyze shifted, zero-padded convolution kernels and fixed BN-derived coefficients.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,numpy as np
from scipy.linalg import toeplitz
sys.path.insert(0,'/work')
from weight_compress import TensorCompression,coeff
M=TensorCompression()
T=M.F.reshape(128,128,7)
embed=np.zeros((8,128,128,8))
for r in range(8):
    for k in range(7):
        s=r+k-3
        if 0<=s<8:
            embed[r,:,:,s]=T[:,:,k]
g5=np.abs(M.D['bn5_gamma'].astype(float))
u5,_,m5,_,_=coeff(M.D['bn5_beta']/g5)
mu5=g5*m5
dpos=np.einsum('rich,c->ri',embed,mu5)
dpos-=dpos.mean(axis=0,keepdims=True)
print('padding offset variance / BN6 scale squared',
      np.percentile(np.mean(dpos**2,axis=0)/M.gamma**2,[0,10,50,90,100]))
# Weight-overlap effects on homogeneous tensor orders.
factors=[]
for i in range(128):
    E=embed[:,i].reshape(8,-1)
    G=E@E.T
    sig=np.sqrt(np.diag(G)); R=G/sig[:,None]/sig[None,:]
    den=np.sum(G)
    factors.append([np.sum(sig[:,None]*sig[None,:]*R**n)/den for n in (1,2,3,4,6,8)])
print('median pooling factors for tensor orders 1,2,3,4,6,8',
      np.median(factors,axis=0))
ac=np.array([np.sum(T[:,:,:7-d]*T[:,:,d:])/np.sum(T*T) for d in range(7)]+[0.])
spatial=toeplitz(ac)
print('weight-derived spatial covariance eigenvalues',np.linalg.eigvalsh(spatial))
np.savez('/work/pooling_geometry.npz',embed=embed,dpos=dpos,spatial=spatial)

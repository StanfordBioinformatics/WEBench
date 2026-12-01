# WHY: Save sufficient statistics for bounded sensor calibration and inspect source weight sensitivity by covariance axis.
import numpy as np
D=np.load('/work/source_arrays.npz'); M=np.load('/work/moments.npz')
C=M['C']; planes=D['planes'].astype(int)
B=np.zeros((12,12)); ev=np.zeros(12)
for k,ix in enumerate(planes):
    vals,V=np.linalg.eigh(C[np.ix_(ix,ix)])
    B[np.ix_(ix,[2*k,2*k+1])]=V
    ev[2*k:2*k+2]=vals
F=D['W1']@D['P']@B@np.diag(np.sqrt(ev))
print('first-layer sensitivity to pairwise minor/major standardized axes:')
print(np.linalg.norm(F,axis=0).reshape(6,2))
print('fraction of squared weight norm on major axes',
      np.sum(F[:,1::2]**2)/np.sum(F**2))
print('normalized cross-pair covariance')
T=B@np.diag(1/np.sqrt(ev))
R=T.T@C@T
print(np.round(R,3))
np.savez('/work/calibration_stats.npz',
         C=C, S=M['S'], scatter=15*M['S'], m=M['m'],
         mu=D['mu'], planes=planes, n=np.array(16),
         B=B, eig=ev)

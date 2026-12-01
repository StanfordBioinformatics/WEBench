# WHY: Encode the weight-only centered-logit rank-10 approximation with box-positive abs units; no EXECUTE results are used.
import numpy as np
from scipy.linalg import solve_triangular
from pathlib import Path
import shutil
D=np.load('/work/source_arrays.npz'); S=np.load('/work/moments.npz'); T=np.load('/work/design.npz')
lo,hi,X=[D[k] for k in ['box_lo','box_hi','calibration']]
mu,cov=S['mean'],S['cov']; L,k=T['L'],T['k']
R=np.linalg.cholesky(cov)
H=np.eye(12)-np.ones((12,12))/12
M=L@R
_,_,vh=np.linalg.svd(H@M,full_matrices=False)
Q=vh[:10].T
Mhat=(M@Q)@Q.T
Lhat=solve_triangular(R.T,Mhat.T,lower=False).T
residual=np.linalg.norm(M-Mhat)/np.sqrt(12)
allowance=0.02*2.722005621256529
assert residual < (2/3)*allowance
U,sv,_=np.linalg.svd(Lhat,full_matrices=False)
Clinear=U[:,:10]
Vlinear=Clinear.T@Lhat
minlin=np.maximum(Vlinear,0)@lo+np.minimum(Vlinear,0)@hi
shift=1-minlin
khat=k+(L-Lhat)@mu
V=np.vstack([T['nonlin_V'],Vlinear])
d=np.concatenate([T['nonlin_d'],shift])
C=np.column_stack([T['nonlin_C'],Clinear])
e=khat-Clinear@shift
shutil.copyfile('/work/answer.npz','/work/rms_primary.npz')
np.savez('/work/centered.npz',V=V,d=d,C=C,e=e)
shutil.copyfile('/work/centered.npz','/work/answer.npz')
print('Final fixed design: 82 nonlinear + 10 box-positive affine abs units.')
print('Full affine weight RMS:',residual,'budget:',(2/3)*allowance)
print('Centered affine weight RMS:',np.linalg.norm(H@(M-Mhat))/np.sqrt(12))
print('Affine factorization residual:',np.linalg.norm(Clinear@Vlinear-Lhat))
print('Largest parameter:',max(abs(z).max() for z in [V,d,C,e]))
perm=np.load('/work/test_order.npy')
for t in range(14):
    np.save(f'/work/recheck_{t:02d}.npy',X[perm[16*t:16*t+16]])
np.save('/work/recheck_14.npy',X[perm[224:232]])
print('Prepared candidate-only rechecks for the 232 vectors whose source outputs are already available.')

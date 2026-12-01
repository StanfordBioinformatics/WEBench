# WHY: Analyze affine coefficient matrices implied by the ReLU identity and large-bias units, using only weights and covariance.
import numpy as np
S=np.load('/work/source_arrays.npz'); T=np.load('/work/stats.npz'); G=np.load('/work/geometry.npz')
w,b,a,c=[S[k] for k in ('src_W','src_b','src_A','src_c')]
mu,cov=T['mu'],T['cov']; lab=G['labels']
pos=np.flatnonzero(b/np.linalg.norm(w,axis=1)>1)
neg=np.flatnonzero(G['means']/G['std'] < -2)
print('large positive bias units',pos)
print('negative-moment units',neg)
print('large-bias output columns\n',np.round(a[:,pos],5))
ev,Q=np.linalg.eigh(cov); sqrtcov=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
for name,L in [
    ('half AW',.5*a@w),
    ('positive-folded',.5*a@w+.5*a[:,pos]@w[pos]),
    ('positive+negative folded',.5*a@w+.5*a[:,pos]@w[pos]-.5*a[:,neg]@w[neg])
]:
    print(name)
    print('sv euclidean',np.linalg.svd(L,compute_uv=False))
    ss=np.linalg.svd(L@sqrtcov,compute_uv=False)
    print('sv covariance',ss)
    print('rank6 residual RMS',np.linalg.norm(ss[6:])/np.sqrt(12))
print('high-bias W sv',np.linalg.svd(w[pos],compute_uv=False))
print('pos expected sigma margin',G['means'][pos]/G['std'][pos])

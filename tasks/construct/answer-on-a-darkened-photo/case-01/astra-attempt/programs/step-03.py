# WHY: Analyze kernel sums and geometric kernel compression, using weights only.
import numpy as np
Z=np.load('/work/source_weights.npz')
def report(name,m):
    n=np.linalg.norm(m,axis=1)
    c=m@m.T/np.maximum(np.outer(n,n),1e-20); np.fill_diagonal(c,-2)
    s=np.linalg.svd(m,compute_uv=False)
    print(name, 'rank energies',
          [(r,round(float((s[:r]**2).sum()/(s*s).sum()),3))
           for r in [4,8,16,24,32,48] if r<=len(s)],
          'nearest cos',np.round(np.quantile(c.max(1),[0,.25,.5,.75,1]),3))
for i in range(1,7):
    w=Z[f'conv{i}_w']
    report(f'conv{i} DC',w.sum((2,3)))
# A fixed geometric projection: least squares between kernel coefficients in
# a translation-invariant, low-frequency-weighted Fourier inner product.
def project(src,dst,ell):
    src=np.asarray(src);dst=np.asarray(dst)
    K=lambda a,b: np.exp(-((a[:,None]-b[None,:])/ell)**2/2)
    return np.linalg.solve(K(dst,dst)+1e-6*np.eye(len(dst)),K(dst,src))
for ell in [1,2,3]:
    p=project(np.arange(-2,3),np.arange(-1,2),ell)
    # Enforce exact preservation of each original coefficient's DC gain.
    p+=(1-p.sum(0))[None,:]/3
    w=np.einsum('oihw,kw->oihk',Z['conv1_w'],p)
    print('projection ell',ell,np.round(p,3))
    report('compressed conv1',w.reshape(32,-1))
print('conv4 center and DC off-diagonal norms',
      np.linalg.norm(Z['conv4_w'][:,:,1,1]),np.linalg.norm(Z['conv4_w'].sum((2,3))))
for k in ['fc1_w','fc2_w']:
    w=Z[k]
    print(k,'row-sum quantiles',np.round(np.quantile(w.sum(1),[0,.1,.25,.5,.75,.9,1]),3))

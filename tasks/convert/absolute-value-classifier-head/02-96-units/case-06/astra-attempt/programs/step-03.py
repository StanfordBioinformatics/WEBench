# WHY: Quantify weight-only approximation bounds and the affine rank; no individual inputs are evaluated.
import numpy as np
w=W['src_W']; b=W['src_b']; a=W['src_A']
z=np.load('/work/weight_inspection.npz'); sm=np.load('/work/summary.npz')
u=z['u']; norms=z['norm']; un=z['un']; mu=sm['mu']; cov=sm['cov']
labels=np.load('/work/groups.npz')['labels']
groups=[np.where(labels==k)[0] for k in np.unique(labels)]
cancel=[]
for g in groups:
    if len(g)>1:
        strengths=a[:,g]*norms[g]
        if np.linalg.norm(strengths.sum(axis=1)) < .02*np.linalg.norm(strengths,axis=0).sum():
            cancel.append(g)
sat=np.where(np.abs(b)/norms>.7)[0]
print('Bias-dominated units:',sat.tolist())
print('Cancel pairs:',[g.tolist() for g in cancel])
def aff_moment(v):
    return np.sqrt(max(0,float(v[:-1]@cov@v[:-1]+(v[:-1]@mu+v[-1])**2)))
for g in cancel:
    p,q=g
    residual1=np.linalg.norm((a[:,p]*norms[p]+a[:,q]*norms[q])/2)*aff_moment(un[p])
    residual2=np.linalg.norm(a[:,q]*norms[q]/2)*aff_moment(un[q]-un[p])
    print('Cancelled abs pair',g.tolist(),'RMS logit bound',(residual1+residual2)/np.sqrt(12))
for extra in [None,126,3,116,72]:
    ids=sat if extra is None else np.r_[sat,extra]
    sig=np.sign(w[ids]@mu+b[ids])
    L=(a@w+(a[:,ids]*sig)@w[ids])/2
    sv=np.linalg.svd(L,compute_uv=False)
    eig,Q=np.linalg.eigh(cov)
    root=(Q*np.sqrt(np.maximum(eig,0)))@Q.T
    svw=np.linalg.svd(L@root,compute_uv=False)
    print('Extra fixed-sign unit:',extra,'nonlinear width',len(groups)-len(cancel)-len(ids))
    print('Affine singular values',np.round(sv,6).tolist())
    print('Covariance-weighted singular values',np.round(svw,6).tolist())
print('Smallest non-bias-dominated singleton strengths:')
single=[int(g[0]) for g in groups if len(g)==1 and g[0] not in sat]
for i in sorted(single,key=lambda i:z['strength'][i])[:12]:
    print(i,float(z['strength'][i]))

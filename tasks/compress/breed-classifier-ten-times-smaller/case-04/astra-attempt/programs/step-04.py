# WHY: Refine weight-derived affine centers for finite padded grids and measure
# kernel factorization errors under stated, fixed spatial metrics.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
def kernel(l):
    w=z[f'conv{l}_w']
    if l!=4: return w
    a=np.zeros((96,96,3,3))
    for g in range(4): a[g*24:g*24+24,g*24:g*24+24]=w[g*24:g*24+24]
    return a
def survival(h,n,s,offsets):
    return np.array([np.mean((s*np.arange(n)+t>=0)&(s*np.arange(n)+t<h)) for t in offsets])
settings={2:(32,16,2,np.arange(-2,3),np.arange(-1,2)),
          3:(16,16,1,np.arange(-2,3,2),np.arange(-2,3,2)),
          4:(8,8,1,np.arange(-1,2),np.arange(-1,2)),
          5:(8,8,1,np.array([0]),np.arange(-3,4)),
          6:(8,8,1,np.arange(-3,4),np.array([0]))}
out={}
for l,prior in [(2,.35),(3,.35),(4,.8),(5,.8),(6,.4)]:
    h,n,s,ys,xs=settings[l]
    q=np.outer(survival(h,n,s,ys),survival(h,n,s,xs))
    a=np.einsum('oiyx,yx->oi',kernel(l),q)
    b=z[f'conv{l}_b']
    lam=.04*np.sum(a*a)/a.shape[1]
    r=lsq_linear(np.vstack((a,np.sqrt(lam)*np.eye(a.shape[1]))),
                 np.r_[-b,np.full(a.shape[1],np.sqrt(lam)*prior)],
                 bounds=(.03,3),tol=1e-12)
    out[f'm{l-1}']=r.x
    out[f'finite_dc{l}']=a
    print('finite center',l-1,'range/median',np.round(np.quantile(r.x,[0,.1,.5,.9,1]),3),
          'relative residual',round(np.linalg.norm(a@r.x+b)/np.linalg.norm(b),4))
for l in [2,3,4,5,6]:
    w=kernel(l)
    if l==4:
        w=w.copy()
        w[np.arange(96),np.arange(96),1,1]+=1
    _,_,_,ys,xs=settings[l]
    pos=np.array([(y,x) for y in ys for x in xs])
    d2=np.sum((pos[:,None]-pos[None,:])**2,axis=-1)
    rows=[]
    for ell in [.7,1.3,2.,3.]:
        R=.2+.78*np.exp(-d2/(2*ell*ell))+.02*np.eye(len(pos))
        L=np.linalg.cholesky(R)
        den=num=0.
        for i in range(w.shape[1]):
            a=w[:,i].reshape(len(w),-1)@L
            ss=np.linalg.svd(a,compute_uv=False)
            den+=ss@ss;num+=ss[0]**2
        rows.append(round(num/den,4))
    print('conv',l,'separable energy ell .7/1.3/2/3',rows)
old=np.load('/work/weight_analysis.npz')
for k in ['stem_full','stem_metric']: out[k]=old[k]
np.savez('/work/weight_analysis.npz',**out)

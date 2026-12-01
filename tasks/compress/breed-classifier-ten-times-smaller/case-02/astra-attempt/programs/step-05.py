# WHY: Refine weight-derived centering directions and inspect an algebraic residual-folding design.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
def full4():
    a=np.zeros((96,96,3,3))
    for g in range(4):a[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
    return a
def dc(a,n,s=1,d=1):
    kh,kw=a.shape[-2:]
    yy=np.arange((n+s-1)//s)*s
    fy=np.array([np.mean((yy+(i-kh//2)*d>=0)&(yy+(i-kh//2)*d<n)) for i in range(kh)])
    fx=np.array([np.mean((yy+(i-kw//2)*d>=0)&(yy+(i-kw//2)*d<n)) for i in range(kw)])
    return np.einsum('oihw,h,w->oi',a,fy,fx)
C={}
A=dc(W['conv1_w'],64,2)
rgb=np.linalg.lstsq(A,-W['conv1_b'],rcond=None)[0]
print('RGB bias-system direction',rgb,'relative residual',np.linalg.norm(A@rgb+W['conv1_b'])/np.linalg.norm(W['conv1_b']))
C['rgb']=rgb
for l,n,s,d,lam,prior in [(2,32,2,1,.005,.35),(3,16,1,2,.015,.35),
                          (4,8,1,1,.025,.7),(5,8,1,1,.02,.85),(6,8,1,1,.04,.4)]:
    a=full4() if l==4 else W[f'conv{l}_w']
    A=dc(a,n,s,d); b=W[f'conv{l}_b']
    scale=np.linalg.norm(A)/np.sqrt(A.shape[1])
    mu=lsq_linear(np.vstack([A,np.sqrt(lam)*scale*np.eye(A.shape[1])]),
                  np.r_[-b,np.full(A.shape[1],prior*np.sqrt(lam)*scale)],
                  bounds=(.05,np.inf),tol=1e-11).x
    C[f'c{l-1}']=mu
    print('c'+str(l-1), 'quantiles',np.round(np.quantile(mu,[0,.1,.5,.9,1]),4),
          'residual',np.linalg.norm(A@mu+b)/np.linalg.norm(b))
a=W['conv6_w']
r=np.sqrt(np.einsum('oihw,i->o',a*a,C['c5']**2))
C['c6']=.4*r/np.median(r)
gate=np.clip(C['c3']/C['c4'],.35,1.)
C['residual_gate']=gate
print('Residual diagonal contraction quantiles',np.quantile(gate,[0,.1,.25,.5,.75,.9,1]))
print('c6 norm-based scale quantiles',np.quantile(C['c6'],[0,.1,.5,.9,1]))
np.savez('/work/design_centers.npz',**C)

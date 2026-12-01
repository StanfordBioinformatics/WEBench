# WHY: Solve weight/bias cancellation equations to inspect scales encoded by folded BN; these are not fits to examples or activations.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/source_weights.npz")
def spatial_matrix(i, n, stride=1, pad=None, dilation=1):
    w=W[f"conv{i}_w"];kh,kw=w.shape[2:]
    if pad is None: pad=(kh//2*dilation,kw//2*dilation)
    nh=(n+2*pad[0]-dilation*(kh-1)-1)//stride+1
    nw=(n+2*pad[1]-dilation*(kw-1)-1)//stride+1
    fy=np.array([np.mean((np.arange(nh)*stride-pad[0]+a*dilation>=0)&
                         (np.arange(nh)*stride-pad[0]+a*dilation<n)) for a in range(kh)])
    fx=np.array([np.mean((np.arange(nw)*stride-pad[1]+a*dilation>=0)&
                         (np.arange(nw)*stride-pad[1]+a*dilation<n)) for a in range(kw)])
    a=np.einsum("oiyx,y,x->oi",w,fy,fx)
    if i==4:
        a0=np.zeros((96,96))
        for g in range(4): a0[24*g:24*g+24,24*g:24*g+24]=a[24*g:24*g+24]
        a=a0
    return a
settings={2:(32,2,None,1,.4),3:(16,1,None,2,.4),4:(8,1,None,1,.8),5:(8,1,(0,3),1,1.),6:(8,1,(3,0),1,.4)}
out={}
for i,(n,st,pad,di,prior) in settings.items():
    a=spatial_matrix(i,n,st,pad,di)
    b=W[f"conv{i}_b"]
    out[f"A{i}"]=a
    lam=.15
    mu=lsq_linear(np.vstack([a,lam*np.eye(a.shape[1])]),
                 np.r_[-b,lam*np.full(a.shape[1],prior)],bounds=(.03,3.)).x
    out[f"mu{i-1}"]=mu
    res=a@mu+b
    print("layer",i,"cancellation RMS",round(np.sqrt(np.mean(res**2)),4),
          "bias RMS",round(np.sqrt(np.mean(b*b)),4),
          "mu quantiles",np.round(np.quantile(mu,[0,.1,.25,.5,.75,.9,1]),3),
          "residual quantiles",np.round(np.quantile(res,[0,.25,.5,.75,1]),3))
    print("mu",np.round(mu,3))
np.savez("/work/weight_scales.npz",**out)

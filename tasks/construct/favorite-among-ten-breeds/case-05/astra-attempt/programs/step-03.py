# WHY: Recover centering directions by constrained least squares between convolution weight sums and biases only.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load('/work/source_weights.npz')
centers={}
def average_sum(w, size, stride=1, dilation=1, groups=1):
    out, inc, kh,kw=w.shape
    oh=(size+2*(dilation*(kh-1)//2)-dilation*(kh-1)-1)//stride+1
    ow=(size+2*(dilation*(kw-1)//2)-dilation*(kw-1)-1)//stride+1
    fh=np.array([np.mean((np.arange(oh)*stride+dilation*(r-kh//2)>=0)&
                        (np.arange(oh)*stride+dilation*(r-kh//2)<size)) for r in range(kh)])
    fw=np.array([np.mean((np.arange(ow)*stride+dilation*(r-kw//2)>=0)&
                        (np.arange(ow)*stride+dilation*(r-kw//2)<size)) for r in range(kw)])
    small=np.einsum('oihw,h,w->oi',w,fh,fw)
    full=np.zeros((out,inc*groups))
    for g in range(groups):
        full[g*(out//groups):(g+1)*(out//groups),g*inc:(g+1)*inc]=small[g*(out//groups):(g+1)*(out//groups)]
    return full
for n,size,stride,dil,groups,prior in [(2,32,2,1,1,.4),(3,16,1,2,1,.4),
                                      (4,8,1,1,4,1.),(5,8,1,1,1,1.1),(6,8,1,1,1,.4)]:
    A=average_sum(D[f'conv{n}_w'],size,stride,dil,groups)
    b=D[f'conv{n}_b']
    s=np.linalg.svd(A,compute_uv=False)
    print("\nlayer",n,"spectrum",np.round(s[[0,len(s)//2,-1]],3),
          "constant centering residual",round(np.linalg.norm(A@np.full(A.shape[1],prior)+b)/np.sqrt(len(b)),3))
    for reg in [.01,.1,.5,1.]:
        scale=np.median(s)*reg**.5
        AA=np.vstack([A,scale*np.eye(A.shape[1])])
        bb=np.r_[-b,scale*np.full(A.shape[1],prior)]
        m=lsq_linear(AA,bb,bounds=(.03,3),tol=1e-10).x
        print(" ridge",reg,"centers",np.round(np.quantile(m,[0,.25,.5,.75,1]),3),
              "bias residual",round(np.linalg.norm(A@m+b)/np.sqrt(len(b)),4),
              "residual mean",round(np.mean(A@m+b),4))
        centers[f'm{n-1}_r{reg}']=m
    centers[f'A{n}']=A
np.savez('/work/centering.npz',**centers)

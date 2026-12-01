# WHY: Solve weight-only affine-balancing equations against folded bias tensors.
# No input examples, network outputs, or hidden activations are computed.
import numpy as np
from scipy.optimize import lsq_linear
D=np.load("/work/source_weights.npz")
out={}
def full_w(j,l):
    w=D[f"m{j}_conv{l}_w"]
    if l!=4: return w
    a=np.zeros((96,96,3,3))
    for g in range(4):
        a[24*g:24*(g+1),24*g:24*(g+1)]=w[24*g:24*(g+1)]
    return a
def dc(w,n,stride=1,dilation=1):
    kh,kw=w.shape[-2:]
    v=[]
    for k in [kh,kw]:
        offs=(np.arange(k)-k//2)*dilation
        ctr=np.arange((n+stride-1)//stride)*stride
        v.append(np.mean((ctr[:,None]+offs>=0)&(ctr[:,None]+offs<n),axis=0))
    return np.einsum("oihw,h,w->oi",w,*v)
geometry={2:(32,2,1),3:(16,1,2),4:(8,1,1),5:(8,1,1),6:(8,1,1)}
for j in range(3):
    print("MEMBER",j)
    for l in range(2,7):
        a=dc(full_w(j,l),*geometry[l])
        b=D[f"m{j}_conv{l}_b"]
        # A fixed weak regularizer keeps poorly determined directions bounded.
        lam=.025*np.mean(np.sum(a*a,axis=0))
        n=a.shape[1]
        aa=np.vstack((a,np.sqrt(lam)*np.eye(n)))
        bb=np.r_[-b,np.sqrt(lam)*np.full(n,0.4)]
        r=lsq_linear(aa,bb,bounds=(0.03,2.5),tol=1e-10,max_iter=200)
        u=r.x
        out[f"m{j}_offset_before{l}"]=u
        out[f"m{j}_dc{l}"]=a
        print("before",l,"offset quantiles",np.round(np.quantile(u,[0,.25,.5,.75,1]),3),
              "bias residual ratio",round(np.linalg.norm(a@u+b)/np.linalg.norm(b),3),
              "fixed-.4 ratio",round(np.linalg.norm(a@np.full(n,.4)+b)/np.linalg.norm(b),3))
np.savez("/work/balancing.npz",**out)

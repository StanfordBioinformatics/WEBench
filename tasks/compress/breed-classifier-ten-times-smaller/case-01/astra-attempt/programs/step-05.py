# WHY: Solve algebraic bias-cancellation systems between source weight tensors.
# No image, network output, or hidden activation is computed.
import numpy as np
from scipy.optimize import lsq_linear
import sys
sys.path.insert(0,"/work")
from weight_ops import expand_group
z=np.load("/work/source_weights.npz")
p=np.load("/work/projected_weights.npz")
out={}
sizes=[None,(64,64,2),(32,32,2),(16,16,1),(8,8,1),(8,8,1),(8,8,1)]
dils={1:1,2:1,3:2,4:1,5:1,6:1}

def dc_matrix(k):
    w=expand_group(z[f"conv{k}_w"],4 if k==4 else 1)
    H,W,s=sizes[k]
    kh,kw=w.shape[2:]
    oh,ow=H//s,W//s
    yy,xx=np.mgrid[:oh,:ow]
    factors=np.zeros((kh,kw))
    for a in range(kh):
        for b in range(kw):
            y=yy*s+(a-kh//2)*dils[k]
            x=xx*s+(b-kw//2)*dils[k]
            factors[a,b]=np.mean((y>=0)&(y<H)&(x>=0)&(x<W))
    return np.einsum("oihw,hw->oi",w,factors)

for l in range(1,6):
    A=dc_matrix(l+1)
    b=z[f"conv{l+1}_b"]
    wp=p[f"w{l}"]
    Q=p[f"q{l}"]
    n=np.sqrt(np.einsum("oik,kl,oil->o",wp,Q,wp))
    n/=np.mean(n)
    an=A@n
    scale=max(.05,-float(an@b)/(an@an))
    prior=scale*n
    # Fixed ridge strength: uncertainty in the folded BN shift is retained.
    lam=.08
    res=lsq_linear(np.vstack([A,np.sqrt(lam)*np.eye(A.shape[1])]),
                   np.r_[-b,np.sqrt(lam)*prior],bounds=(0,np.inf),tol=1e-12)
    m=res.x
    out[f"m{l}"]=m
    out[f"A{l+1}"]=A
    print(l,"offset quantiles",np.round(np.quantile(m,[0,.1,.25,.5,.75,.9,1]),3),
          "prior scale",round(scale,3),
          "relative bias residual",round(float(np.linalg.norm(A@m+b)/np.linalg.norm(b)),3))
    print("  matrix sv quantiles",np.round(np.quantile(np.linalg.svd(A,compute_uv=False),[0,.25,.5,.75,1]),3))
# A scale direction for the final channel space, formed directly from its filters.
n=np.linalg.norm(z["conv6_w"].reshape(128,-1),axis=1)
out["m6"]=.4*n/np.mean(n)
np.savez("/work/channel_directions.npz",**out)
print("Saved tensor-derived directions.")

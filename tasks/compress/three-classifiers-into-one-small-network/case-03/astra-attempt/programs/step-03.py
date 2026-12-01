# WHY: Implement weight-only algebraic preprocessing, including padding-aware
# coefficient sums and fixed affine layer folding. This never evaluates a network.
import os, textwrap
code = r'''
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr

def full_conv(w, layer):
    if layer != 4:
        return w.copy()
    ans=np.zeros((96,96,3,3))
    for g in range(4):
        ans[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return ans

def coverage(n, k, stride=1, dilation=1, padding=None):
    if padding is None: padding=dilation*(k//2)
    out=(n+2*padding-dilation*(k-1)-1)//stride+1
    p=np.arange(out)*stride-padding
    return np.array([np.mean((p+dilation*t>=0)&(p+dilation*t<n)) for t in range(k)])

def cov2(n, shape, stride=1, dilation=1):
    return coverage(n,shape[0],stride,dilation)[:,None]*coverage(n,shape[1],stride,dilation)[None,:]

def dc(w, cov):
    return np.einsum("oihw,hw->oi",w,cov,optimize=True)

def balancing(w,b,cov,prior=.5):
    a=dc(w,cov)
    lam=.12*np.linalg.norm(a)**2/a.shape[1]
    aa=np.vstack([a,np.sqrt(lam)*np.eye(a.shape[1])])
    bb=np.r_[-b,np.full(a.shape[1],np.sqrt(lam)*prior)]
    sol=lsq_linear(aa,bb,bounds=(.04,4.0),tol=1e-10)
    return sol.x, np.linalg.norm(a@sol.x+b)/max(np.linalg.norm(b),1e-12)

def squash_spatial(w, n, stride=1, dilation=1, target=3):
    # Algebraic tap relocation. Average zero-padding coverage is conserved.
    oldcov=cov2(n,w.shape[2:],stride,dilation)
    newcov=cov2(n,(target,target),stride,1)
    out=np.zeros((*w.shape[:2],target,target))
    for a in range(w.shape[2]):
        for b in range(w.shape[3]):
            y=int(np.clip((a-w.shape[2]//2)*dilation,-target//2+1,target//2))+target//2
            x=int(np.clip((b-w.shape[3]//2)*dilation,-target//2+1,target//2))+target//2
            out[:,:,y,x] += w[:,:,a,b]*oldcov[a,b]/newcov[y,x]
    return out

def overlap_ratio(a,b,n=8):
    total=a+b
    target=int(np.clip(total,-1,1))
    valid=n-(max(0,a,total)-min(0,a,total))
    return target+1, max(0,valid)/(n-abs(target))

def fold_tail(k4,k5,k6,alpha4=.8,alpha5=np.sqrt(.5-1/(2*np.pi))):
    # Compose the residual and two separable convolutions, projecting their
    # coefficients onto a 3x3 kernel. Count valid coefficient paths analytically.
    a=k4.copy()
    a[:,:,1,1] += np.eye(96)
    a *= alpha4
    horiz=np.zeros((128,96,3,3))
    for dy in range(3):
        for dx4 in range(3):
            for dx5 in range(7):
                tx,fac=overlap_ratio(dx5-3,dx4-1)
                horiz[:,:,dy,tx] += fac*(k5[:,:,0,dx5]@a[:,:,dy,dx4])
    out=np.zeros((128,96,3,3))
    for dy4 in range(3):
        for dy6 in range(7):
            ty,fac=overlap_ratio(dy6-3,dy4-1)
            for tx in range(3):
                out[:,:,ty,tx] += alpha5*fac*(k6[:,:,dy6,0]@horiz[:,:,dy4,tx])
    return out

def preprocess(W,j):
    w={l:full_conv(np.array(W[f"m{j}_conv{l}_w"]),l) for l in range(1,7)}
    b={l:np.array(W[f"m{j}_conv{l}_b"]) for l in range(1,7)}
    coverage_spec={2:(32,2,1),3:(16,1,2),4:(8,1,1),5:(8,1,1),6:(8,1,1)}
    mu={}; res={}
    for nxt,(n,s,d) in coverage_spec.items():
        mu[nxt-1],res[nxt]=balancing(w[nxt],b[nxt],cov2(n,w[nxt].shape[2:],s,d))
    # A fixed scale rule for the final BN-folded channel reference.
    rn6=np.linalg.norm(w[6].reshape(128,-1),axis=1)
    mu[6]=.9*np.mean(mu[5])*rn6/np.mean(rn6)
    fw1=np.array(W[f"m{j}_fc1_w"])
    fb1=np.array(W[f"m{j}_fc1_b"])
    fw2=np.array(W[f"m{j}_fc2_w"])
    fb2=np.array(W[f"m{j}_fc2_b"])
    # Remove a class-common affine term, which cannot affect argmax.
    fw2-=fw2.mean(axis=0,keepdims=True)
    fb2-=fb2.mean()
    # Smooth positive-part coefficient rule, not evaluated on an image.
    offset=fw1@mu[6]+fb1
    width=1.5*np.mean(mu[6])*np.linalg.norm(fw1,axis=1)
    denom=np.sqrt(offset**2+width**2+1e-20)
    gate=.5*(1+offset/denom)
    intercept=.5*width**2/denom
    head=(fw2*gate[None,:])@fw1
    head_b=fb2+fw2@(gate*fb1+intercept)
    tail=fold_tail(w[4],w[5],w[6])
    tail_center=b[6]+dc(w[6],cov2(8,w[6].shape[2:]))@mu[5]
    sal={}
    sal[6]=np.sum(head**2,axis=0)+1e-12
    sal[3]=np.einsum("oihw,o->i",tail**2,sal[6],optimize=True)
    sal[2]=np.einsum("oihw,o->i",w[3]**2,sal[3],optimize=True)
    sal[1]=np.einsum("oihw,o->i",w[2]**2,sal[2],optimize=True)
    return dict(w=w,b=b,mu=mu,res=res,head=head,head_b=head_b,
                tail=tail,tail_center=tail_center,sal=sal,
                gate=gate,head_reference=head@mu[6]+head_b)
'''
open("/work/compress_weights.py","w").write(code)
import sys
sys.path.insert(0,"/work")
from compress_weights import preprocess
import numpy as np, pickle
models=[preprocess(W,j) for j in range(3)]
with open("/work/weight_preprocess.pkl","wb") as f: pickle.dump(models,f)
for j,m in enumerate(models):
    print("member",j)
    print("balancing residuals", {k:round(v,3) for k,v in m["res"].items()})
    for l in range(1,7):
        print(" reference",l,np.round(np.quantile(m["mu"][l],[.1,.5,.9]),3))
    print("head gate q10/50/90",np.round(np.quantile(m["gate"],[.1,.5,.9]),3))
    print("head coefficient offset",np.round(m["head_reference"],3))
    print("tail coefficient norm",round(np.linalg.norm(m["tail"]),3))

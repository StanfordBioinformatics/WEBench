# WHY: Factor folded bias tensors into weight-derived centering constants; no inputs or activations are used.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
def dense(w,i):
    if i!=4: return w.copy()
    z=np.zeros((96,96,3,3))
    for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return z
def dc(w, size, stride=1, dilation=1):
    kh,kw=w.shape[-2:]
    def frac(k):
        offsets=(np.arange(k)-k//2)*dilation
        centers=np.arange(0,size,stride)
        return np.mean((centers[:,None]+offsets[None,:]>=0)&(centers[:,None]+offsets[None,:]<size),axis=0)
    return np.einsum("oihw,h,w->oi",w,frac(kh),frac(kw))
R={}
for i,n,st,di in [(2,32,2,1),(3,16,1,2),(4,8,1,1),(5,8,1,1),(6,8,1,1)]:
    a=dc(dense(S[f"conv{i}_w"],i),n,st,di)
    b=S[f"conv{i}_b"]
    row=np.linalg.norm(S[f"conv{i}_w"].reshape(len(b),-1),axis=1)
    av=a.sum(1)
    m=max(.05,-np.dot(av/row,b/row)/np.dot(av/row,av/row))
    print("\nlayer",i,"scalar center",round(m,3),"scalar relative residual",round(np.linalg.norm(b+m*av)/np.linalg.norm(b),3))
    for reg in [.03,.1,.3,1.]:
        # Ridge penalty is expressed entirely in the parameter-tensor factorization.
        aa=a/row[:,None]; bb=-b/row
        lam=reg*np.linalg.norm(aa,'fro')**2/aa.shape[1]
        fit=lsq_linear(np.vstack([aa, np.sqrt(lam)*np.eye(aa.shape[1])]),
                       np.r_[bb,np.full(aa.shape[1],np.sqrt(lam)*m)],
                       bounds=(.02,4.0),tol=1e-10)
        mu=fit.x
        print(" reg",reg,"center quantiles",np.round(np.quantile(mu,[0,.25,.5,.75,1]),3),
              "relative residual",round(np.linalg.norm(b+a@mu)/np.linalg.norm(b),3))
        if reg==.1:
            R[f"mu{i-1}"]=mu
            R[f"beta{i}"]=b+a@mu
            R[f"dc{i}"]=a
    print("bias vs row-sum correlation",round(float(np.corrcoef(b,av)[0,1]),3))
f=S["fc1_w"]
print("\nfc1 row sums quantiles",np.quantile(f.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 normalized row sums",np.quantile(f.sum(1)/np.linalg.norm(f,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column sum quantiles",np.quantile(S["fc2_w"].sum(0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/bias_factorization.npz",**R)

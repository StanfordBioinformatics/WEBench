# WHY: Implement and run weight-only channel compression; optimize only tensor reconstruction.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter

def geometry(shape,n,stride=1,dilation=1):
    vs=[]
    for k in shape:
        off=(np.arange(k)-k//2)*dilation
        ctr=np.arange((n+stride-1)//stride)*stride
        vs.append(np.mean((ctr[:,None]+off>=0)&(ctr[:,None]+off<n),axis=0))
    return vs[0][:,None]*vs[1][None,:]

def dc(w,n,stride=1,dilation=1):
    return np.einsum("oihw,hw->oi",w,geometry(w.shape[-2:],n,stride,dilation))

def resize_kernel(w,shape,n,stride=1,old_dilation=1):
    old=w.shape[-2:]
    maps=[]
    for a,b in zip(old,shape):
        mat=np.zeros((b,a))
        if b==a:
            mat=np.eye(a)
        else:
            pos=np.linspace(0,b-1,a) if a>1 else np.array([(b-1)/2])
            for i,p in enumerate(pos):
                lo=int(np.floor(p)); hi=min(lo+1,b-1)
                mat[lo,i]+=1-(p-lo)
                mat[hi,i]+=p-lo
        maps.append(mat)
    weighted=w*geometry(old,n,stride,old_dilation)
    v=np.einsum("ah,oihw,bw->oiab",maps[0],weighted,maps[1],optimize=True)
    return v/geometry(shape,n,stride,1)

def kmeans(F,q,k,seed,iterations=70):
    rng=np.random.default_rng(seed)
    norms=np.sum(F*F,axis=1)
    ids=[int(rng.choice(len(F),p=q*norms/(q@norms)))]
    dist=np.sum((F-F[ids[0]])**2,axis=1)
    for _ in range(1,k):
        prob=q*dist
        new=int(rng.choice(len(F),p=prob/prob.sum()))
        ids.append(new)
        dist=np.minimum(dist,np.sum((F-F[new])**2,axis=1))
    B=F[ids].copy()
    old=None
    for _ in range(iterations):
        dd=norms[:,None]+np.sum(B*B,axis=1)[None,:]-2*F@B.T
        labels=dd.argmin(axis=1)
        if old is not None and np.array_equal(labels,old): break
        old=labels.copy()
        for c in range(k):
            ix=labels==c
            if ix.any():
                B[c]=np.average(F[ix],axis=0,weights=q[ix])
            else:
                bad=int(np.argmax(q*np.min(dd,axis=1)))
                B[c]=F[bad]
    err=np.sum(q*np.sum((F-B[labels])**2,axis=1))
    return err,B,labels

def positive_sparse(F,B,sparsity=3):
    # Batched nonnegative orthogonal matching pursuit, using only weight rows.
    n=len(F); k=len(B)
    gram=B@B.T
    cross=F@B.T
    ids=np.empty((n,0),dtype=int)
    coeff=np.empty((n,0))
    residcorr=cross.copy()
    rr=np.arange(n)
    for t in range(sparsity):
        score=residcorr/np.sqrt(np.maximum(np.diag(gram),1e-14))[None,:]
        if t:
            score[rr[:,None],ids]=-np.inf
        best=score.argmax(axis=1)
        ids=np.c_[ids,best]
        m=t+1
        h=cross[rr[:,None],ids]
        g=gram[ids[:,:,None],ids[:,None,:]]
        best_obj=np.zeros(n)
        best_coef=np.zeros((n,m))
        for mask in range(1,1<<m):
            use=np.flatnonzero([(mask>>a)&1 for a in range(m)])
            gg=g[:,use[:,None],use[None,:]]
            hh=h[:,use]
            reg=1e-9*np.maximum(np.trace(gg,axis1=1,axis2=2)/len(use),1e-8)
            gg=gg+reg[:,None,None]*np.eye(len(use))[None,:,:]
            cc=np.linalg.solve(gg,hh[...,None])[...,0]
            ok=np.all(cc>=-1e-9,axis=1)
            cc=np.maximum(cc,0)
            obj=np.einsum("ni,nij,nj->n",cc,gg,cc)-2*np.sum(cc*hh,axis=1)
            take=ok&(obj<best_obj)
            best_obj[take]=obj[take]
            best_coef[take]=0
            for a,c in enumerate(use):
                best_coef[take,c]=cc[take,a]
        coeff=best_coef
        residcorr=cross-np.einsum("na,nak->nk",coeff,gram[ids])
    A=np.zeros((n,k))
    A[rr[:,None],ids]=coeff
    return A

def compress(w,b,scale,importance,k,sigma,seed,head=False):
    n=len(w); shape=w.shape[1:]
    # Scale vectors and all fitting targets originate in supplied tensors.
    raw=np.c_[(w/scale[:,None,None,None]).reshape(n,-1), b/scale]
    sw=gaussian_filter(w/scale[:,None,None,None],
                       sigma=(0,0,sigma,sigma),mode="reflect")
    feat=sw.reshape(n,-1)
    typical=np.sqrt(np.median(np.sum(feat*feat,axis=1)))
    bias_weight=.35 if not head else .8
    F=np.c_[feat,bias_weight*b/scale]
    # The constant coordinate regularizes positive expansion coefficients.
    const=.35*typical
    F=np.c_[F,np.full(n,const)]
    q=importance*scale*scale
    q=q/np.mean(q)
    q=np.clip(q,.05,20)
    runs=[kmeans(F,q,k,seed+157*r) for r in range(12)]
    error,B0,labels=min(runs,key=lambda z:z[0])
    B=B0.copy()
    A=np.eye(k)[labels]
    mass=np.maximum(np.bincount(labels,weights=q,minlength=k),1e-6)
    anchor=.3
    best=None
    for it in range(24):
        A=positive_sparse(F,B,3 if head else 2)
        loss=np.sum(q[:,None]*(F-A@B)**2)+anchor*np.sum(mass[:,None]*(B-B0)**2)
        if best is None or loss<best[0]:
            best=(loss,A.copy(),B.copy())
        lhs=A.T@(q[:,None]*A)+anchor*np.diag(mass)
        rhs=A.T@(q[:,None]*F)+anchor*mass[:,None]*B0
        B=np.linalg.solve(lhs+1e-9*np.eye(k),rhs)
    _,A,B=best
    R0=np.stack([np.average(raw[labels==c],axis=0,weights=q[labels==c])
                 if np.any(labels==c) else raw[0] for c in range(k)])
    lhs=A.T@(q[:,None]*A)+anchor*np.diag(mass)
    rhs=A.T@(q[:,None]*raw)+anchor*mass[:,None]*R0
    R=np.linalg.solve(lhs+1e-9*np.eye(k),rhs)
    # Positive homogeneous rescaling fixes the normalization of each basis.
    level=np.maximum(B[:,-1]/const,.15)
    R=R/level[:,None]
    A=A*level[None,:]
    mapping=scale[:,None]*A
    ws=R[:,:-1].reshape((k,)+shape)
    bs=R[:,-1]
    rel=np.sqrt(np.sum(q[:,None]*(F-A@(B/level[:,None]))**2)/
                np.sum(q[:,None]*F**2))
    rawrel=np.sqrt(np.sum(q[:,None]*(raw-A@R)**2)/np.sum(q[:,None]*raw**2))
    print("compression",n,"->",k,"metric residual",round(rel,4),
          "raw residual",round(rawrel,4),"map row-sum q",
          np.round(np.quantile(A.sum(axis=1),[0,.25,.5,.75,1]),3),flush=True)
    return ws,bs,mapping
'''
open("/work/compress_lib.py","w").write(code)
exec(compile(code,"/work/compress_lib.py","exec"))
D=np.load("/work/source_weights.npz")
U=np.load("/work/balancing.npz")
I=np.load("/work/importance.npz")
result={}
maps={}
deltas={}
for l,k,sigma in [(1,16,.9),(2,32,.6),(3,48,.5)]:
    rows=[];bs=[];us=[];ss=[]
    for j in range(3):
        w=D[f"m{j}_conv{l}_w"].copy()
        b=D[f"m{j}_conv{l}_b"].copy()
        if l>1:
            n,stride,dil=(32,2,1) if l==2 else (16,1,2)
            b=b+dc(w,n,stride,dil)@deltas[j]
            w=np.einsum("oihw,ik->okhw",w,maps[j],optimize=True)
            w=resize_kernel(w,(3,3),n,stride,dil)
        rows.append(w)
        bs.append(b)
        us.append(U[f"m{j}_offset_before{l+1}"])
        ss.append(I[f"m{j}_s{l}"])
    w,b,A=compress(np.concatenate(rows),np.concatenate(bs),
                   np.concatenate(us),np.concatenate(ss),k,sigma,1000+l)
    if l==1:
        padded=np.zeros((16,3,5,5))
        padded[:,:,1:4,:]=w
        result["c1_w"]=padded
    else:
        result[f"c{l}_w"]=w
    result[f"c{l}_b"]=b
    nsrc=len(rows[0])
    for j in range(3):
        maps[j]=A[j*nsrc:(j+1)*nsrc]
        deltas[j]=us[j]-maps[j].sum(axis=1)
        result[f"map{l}_{j}"]=maps[j]
        result[f"delta{l}_{j}"]=deltas[j]
np.savez("/work/early_compression.npz",**result)

# WHY: Define a parameter-only compression algorithm: bias factorization, kernel projection,
# and nonnegative channel factorization. No network is evaluated.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.optimize import lsq_linear, nnls
from scipy.linalg import block_diag

def coords(h,w,dy=1,dx=1):
    return np.array([(dy*(i-h//2),dx*(j-w//2)) for i in range(h) for j in range(w)],float)

def spatial_metric(p,q=None,length=2.):
    if q is None:q=p
    return (1+((p[:,None]-q[None,:])**2).sum(-1)/length**2)**-.5

def project_spatial(w,oldcoords,newshape,length=1.5,ridge=.02):
    # A fixed coefficient-space projection, constrained to preserve kernel sums.
    p=coords(*newshape)
    G=spatial_metric(p,length=length)
    H=spatial_metric(p,oldcoords,length=length)
    G+=ridge*np.eye(len(p))
    R=np.linalg.solve(G,H)
    one=np.linalg.solve(G,np.ones(len(p)))
    R+=one[:,None]*(1-R.sum(0))[None,:]/one.sum()
    return np.einsum("ois,ts->oit",w.reshape(*w.shape[:2],-1),R).reshape(*w.shape[:2],*newshape)

def expand_group(w,groups=4):
    o,i,h,v=w.shape
    z=np.zeros((o,i*groups,h,v))
    for g in range(groups):
        z[g*(o//groups):(g+1)*(o//groups),g*i:(g+1)*i]=w[g*(o//groups):(g+1)*(o//groups)]
    return z

def boundary_sum(w,size,dilation=1):
    p=coords(*w.shape[-2:],dy=dilation,dx=dilation)
    a=np.maximum(0,1-np.abs(p[:,0])/size)*np.maximum(0,1-np.abs(p[:,1])/size)
    return np.einsum("ois,s->oi",w.reshape(*w.shape[:2],-1),a)

def centers(A,j,penalty=.04):
    out={}
    for k in range(2,7):
        w=A[f"m{j}_conv{k}_w"]
        if k==4:w=expand_group(w)
        K=boundary_sum(w,{2:32,3:16,4:8,5:8,6:8}[k],2 if k==3 else 1)
        b=A[f"m{j}_conv{k}_b"]
        p=.8 if k in [4,5] else .4
        lam=penalty*np.mean(np.sum(K*K,axis=0))
        B=np.r_[K,np.sqrt(lam)*np.eye(K.shape[1])]
        rhs=np.r_[-b,np.full(K.shape[1],np.sqrt(lam)*p)]
        out[k-1]=lsq_linear(B,rhs,bounds=(.03,2.),tol=1e-10).x
    out[6]=np.full(128,.35)
    return out

def coefficient_metric(w,cin,length):
    h,v=w.shape[-2:]
    return np.kron(cin,spatial_metric(coords(h,v),length=length))

def metric_factor(C):
    d,u=np.linalg.eigh((C+C.T)/2)
    return (u*np.sqrt(np.maximum(d,1e-9)))@u.T

def factor_rows(w,b,t,k,cin,length,importance=None,seed=0,restarts=12,terms=2):
    n,ic,h,v=w.shape
    raw=np.c_[w.reshape(n,-1),b]
    C=coefficient_metric(w,cin,length)
    # Bias is a coefficient in the tensor factorization, not an evaluated output.
    C=block_diag(C,[[.25]])
    L=metric_factor(C)
    V=raw@L
    norm=np.linalg.norm(V,axis=1)
    U=V/np.maximum(norm[:,None],1e-12)
    R=raw/np.maximum(norm[:,None],1e-12)
    if importance is None:importance=np.ones(n)
    weights=np.maximum(importance*norm,1e-8)**2
    weights/=weights.mean()
    best=None
    rng=np.random.default_rng(seed)
    for rep in range(restarts):
        chosen=[int(rng.choice(n,p=weights/weights.sum()))]
        dist=np.maximum(0,1-U@U[chosen[0]])
        while len(chosen)<k:
            probs=weights*dist**2
            probs[chosen]=0
            if probs.sum()<1e-15:
                remaining=np.setdiff1d(np.arange(n),chosen)
                nxt=int(rng.choice(remaining))
            else:nxt=int(rng.choice(n,p=probs/probs.sum()))
            chosen.append(nxt)
            dist=np.minimum(dist,np.maximum(0,1-U@U[nxt]))
        P=U[chosen].copy()
        old=None
        for iteration in range(150):
            match=U@P.T
            lab=match.argmax(1)
            if old is not None and np.array_equal(lab,old):break
            old=lab.copy()
            for c in range(k):
                mask=lab==c
                if mask.any():
                    p=np.sum(weights[mask,None]*U[mask],axis=0)
                    P[c]=p/np.linalg.norm(p)
                else:
                    err=weights*np.maximum(0,1-match.max(1))**2
                    idx=int(np.argmax(err))
                    P[c]=U[idx]
        loss=np.sum(weights*(1-np.maximum(U@P.T,0).max(1)**2))
        if best is None or loss<best[0]:best=(loss,lab.copy())
    loss,lab=best
    prot=np.zeros((k,raw.shape[1]))
    tp=np.zeros(k)
    for c in range(k):
        mask=lab==c
        if not mask.any():
            idx=int(np.argmax(weights))
            mask=np.arange(n)==idx
        p=np.average(R[mask],axis=0,weights=weights[mask])
        scale=np.linalg.norm(p@L)
        prot[c]=p/scale
        tp[c]=np.average(t[mask]/norm[mask],weights=weights[mask])/scale
    Q=prot@L
    cosine=U@Q.T
    M=np.zeros((n,k))
    for i in range(n):
        candidates=np.argsort(cosine[i])[-min(terms,k):]
        coeff,_=nnls(Q[candidates].T,V[i])
        M[i,candidates]=coeff
    resid=(raw-M@prot)@L
    err=np.sqrt(np.sum(importance[:,None]**2*resid**2)/
                np.sum(importance[:,None]**2*V**2))
    # Coefficient Gram matrix for the following tensor's channel metric.
    gram=Q@Q.T
    gram/=np.sqrt(np.diag(gram)[:,None]*np.diag(gram)[None,:])
    gram=.35*np.eye(k)+.50*gram+.15*gram**2
    cout=gram*tp[:,None]*tp[None,:]
    diag={"relative_error":float(err),"cosine_quantiles":np.quantile(cosine.max(1),[0,.1,.25,.5,.75,1]),
          "prototype_centers":np.quantile(tp,[0,.25,.5,.75,1]),
          "terms":terms}
    return prot[:,:-1].reshape(k,ic,h,v),prot[:,-1],tp,M,cout,diag

def linear_importance(A,j):
    K4=expand_group(A[f"m{j}_conv4_w"]).sum((2,3))+np.eye(96)
    K5=A[f"m{j}_conv5_w"].sum((2,3))
    K6=A[f"m{j}_conv6_w"].sum((2,3))
    F2=A[f"m{j}_fc2_w"].copy()
    F2-=F2.mean(0,keepdims=True)
    H=F2@A[f"m{j}_fc1_w"]@K6@K5@K4
    imp={}
    for k in [3,2,1]:
        z=np.linalg.norm(H,axis=0)
        # Mix direct class-path importance with a floor to retain diverse filters.
        imp[k]=np.sqrt(.5+.5*(z/np.maximum(np.sqrt(np.mean(z*z)),1e-12))**2)
        if k>1:H=H@A[f"m{j}_conv{k}_w"].sum((2,3))
    return imp

def early_layers(A,members,terms=2,seed=0):
    cen={j:centers(A,j) for j in members}
    imp={j:linear_importance(A,j) for j in members}
    out={}
    maps={}
    shared={}
    cin=.8*np.ones((3,3))+.2*np.eye(3)
    prev_t=None
    for k,nout in [(1,16),(2,32),(3,48)]:
        Ws=[];Bs=[];Ts=[];Is=[]
        lengths={1:4.,2:1.5,3:1.}
        for j in members:
            w=A[f"m{j}_conv{k}_w"].copy()
            b=A[f"m{j}_conv{k}_b"].copy()
            if k==1:
                w=np.pad(w,((0,0),(0,0),(1,1),(0,0)))
            else:
                delta=cen[j][k-1]-maps[j,k-1]@prev_t
                b+=boundary_sum(w,32 if k==2 else 16,1 if k==2 else 2)@delta
                w=np.einsum("oihw,ir->orhw",w,maps[j,k-1])
                old=coords(*w.shape[-2:],dy=1 if k==2 else 2,dx=1 if k==2 else 2)
                w=project_spatial(w,old,(3,3),length=lengths[k])
            Ws.append(w);Bs.append(b);Ts.append(cen[j][k]);Is.append(imp[j][k])
        w,b,tp,M,cout,diag=factor_rows(np.concatenate(Ws),np.concatenate(Bs),np.concatenate(Ts),
                                     nout,cin,lengths[k],np.concatenate(Is),seed+k,terms=terms)
        for pos,j in enumerate(members):
            n=Ws[pos].shape[0]
            maps[j,k]=M[pos*n:(pos+1)*n]
        out[f"c{k}_w"]=w
        out[f"c{k}_b"]=b
        shared[k]=tp
        prev_t=tp
        cin=cout
        print("members",members,"layer",k,diag,flush=True)
    return out,maps,shared,cen,cin
'''
open("/work/weight_compress.py","w").write(code)
print("Saved parameter-only compression functions.")

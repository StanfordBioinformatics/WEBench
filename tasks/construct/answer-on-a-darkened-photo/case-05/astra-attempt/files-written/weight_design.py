
import numpy as np
from scipy.linalg import eigh

def spatial_cov(pos, ell=1.5, white=.025):
    p=np.asarray(pos,float)
    d=p[:,None,:]-p[None,:,:]
    return (1-white)*np.exp(-np.sum(d*d,axis=-1)/(2*ell*ell))+white*np.eye(len(p))

def project_axis(w, old, new, axis, ell=1.5):
    old=np.asarray(old,float); new=np.asarray(new,float)
    def cov(a,b):
        d=a[:,None]-b[None,:]
        return .975*np.exp(-d*d/(2*ell*ell))+.025*(np.abs(d)<1e-10)
    C=cov(new,new); D=cov(new,old)
    P=np.linalg.solve(C,D)
    u=np.linalg.solve(C,np.ones(len(new))); u/=u.sum()
    P+=u[:,None]*(1-P.sum(axis=0))[None,:]
    q=np.moveaxis(w,axis,-1)@P.T
    return np.moveaxis(q,-1,axis)

def metric_conv(w,b,ell=1.2,bias_scale=.4,color=False):
    o,n,h,k=w.shape
    pos=np.array([(i,j) for i in range(h) for j in range(k)])
    C=spatial_cov(pos,ell)
    L=np.linalg.cholesky(C)
    z=(w.reshape(o,n,h*k)@L)
    if color:
        Cc=.8*np.ones((3,3))+.2*np.eye(3)
        Lc=np.linalg.cholesky(Cc)
        z=np.einsum("oip,ij->ojp",z,Lc)
    return np.c_[z.reshape(o,-1),bias_scale*b]

def coalesce(M,A,K,importance=None,axial=False,trials=24,seed=0):
    # Minimize weighted reconstruction error of parameter rows.
    # Each source row uses one nonnegative coefficient and one prototype.
    # In axial mode a sign is permitted, since the rows will be inside abs().
    M=np.asarray(M,float); A=np.asarray(A,float)
    n,d=A.shape
    imp=np.ones(n) if importance is None else np.asarray(importance,float)
    imp=imp/(np.sqrt(np.mean(imp**2))+1e-30)
    wt=imp**2
    norm=np.sum(A*A,axis=1)
    rng=np.random.default_rng(seed)
    best=None
    for tr in range(trials):
        indices=[]
        residual=wt*norm
        for j in range(K):
            if j==0 and tr==0:
                ix=int(np.argmax(residual))
            else:
                ix=int(rng.choice(n,p=(residual+1e-16)/(residual+1e-16).sum()))
            if ix in indices:
                ix=next(i for i in np.argsort(-residual) if i not in indices)
            indices.append(ix)
            v=A[ix]/(np.linalg.norm(A[ix])+1e-30)
            dot=A@v
            score=dot*dot if axial else np.maximum(dot,0)**2
            residual=np.minimum(residual,wt*np.maximum(norm-score,0))
            residual[indices]=0
        V=A[indices].copy()
        R=M[indices].copy()
        old_obj=np.inf
        for it in range(55):
            vn=np.sum(V*V,axis=1)+1e-30
            D=A@V.T
            score=D*D/vn if axial else np.maximum(D,0)**2/vn
            lab=np.argmax(score,axis=1)
            selected=D[np.arange(n),lab]/vn[lab]
            if not axial: selected=np.maximum(selected,0)
            obj=np.sum(wt*np.maximum(norm-score[np.arange(n),lab],0))
            for j in range(K):
                rows=np.flatnonzero(lab==j)
                if not len(rows):
                    err=wt*np.maximum(norm-score[np.arange(n),lab],0)
                    ix=int(np.argmax(err))
                    V[j]=A[ix]; R[j]=M[ix]
                    lab[ix]=j
                    continue
                X=A[rows]*imp[rows,None]
                # Principal ray of a cluster. The eigensystem is in row space.
                G=X@X.T
                ev,eu=eigh(G,subset_by_index=[len(rows)-1,len(rows)-1])
                v=eu[:,0]@X
                v/=np.linalg.norm(v)+1e-30
                if np.sum(wt[rows]*(A[rows]@v))<0: v=-v
                a=A[rows]@v
                if not axial: a=np.maximum(a,0)
                den=np.sum(wt[rows]*a*a)
                if den<1e-24:
                    ix=rows[np.argmax(wt[rows]*norm[rows])]
                    R[j]=M[ix]; V[j]=A[ix]
                else:
                    coeff=wt[rows]*a/den
                    R[j]=coeff@M[rows]
                    V[j]=coeff@A[rows]
            if it>6 and abs(old_obj-obj)<=1e-8*(1+obj): break
            old_obj=obj
        vn=np.sum(V*V,axis=1)+1e-30
        D=A@V.T
        score=D*D/vn if axial else np.maximum(D,0)**2/vn
        lab=np.argmax(score,axis=1)
        coef=D[np.arange(n),lab]/vn[lab]
        if not axial: coef=np.maximum(coef,0)
        P=np.zeros((n,K)); P[np.arange(n),lab]=coef
        residual=A-P@V
        obj=np.sum(wt[:,None]*residual**2)
        if best is None or obj<best[0]:
            best=(obj,P.copy(),R.copy(),V.copy())
    obj,P,R,V=best
    rel=np.sqrt(obj/(np.sum(wt[:,None]*A*A)+1e-30))
    return P,R,dict(relative_error=float(rel), objective=float(obj),
                     row_error=np.linalg.norm(A-P@V,axis=1))

def contract_input(w,P):
    return np.einsum("oihw,ij->ojhw",w,P,optimize=True)

def importance_back(w,importance):
    return np.sqrt(np.einsum("o,oihw->i",np.asarray(importance)**2,w*w,optimize=True)+1e-24)

def metric_centered(w,b,anchor,ell=1.2,scale=.6,bias_scale=1.0):
    o,n,h,k=w.shape
    pos=np.array([(i,j) for i in range(h) for j in range(k)])
    L=np.linalg.cholesky(spatial_cov(pos,ell))
    z=(w.reshape(o,n,h*k)@L).reshape(o,-1)
    bc=b+w.sum((2,3))@anchor
    return np.c_[scale*z,bias_scale*bc]

def refine_sparse(M,A,P,R,importance,tau=.5,steps=35):
    wt=np.asarray(importance,float)**2
    wt/=np.mean(wt)
    V=np.linalg.lstsq(P*wt[:,None]**.5,A*wt[:,None]**.5,rcond=None)[0]
    K=P.shape[1]; jj,kk=np.triu_indices(K,1)
    best=None
    for it in range(steps):
        norms=np.linalg.norm(V,axis=1)+1e-30
        V=V/norms[:,None]; R=R/norms[:,None]
        G=np.clip(V@V.T,-1,1); H=(1-tau)*G+tau
        C=A@V.T
        single=np.maximum(C,0)**2
        labs=np.argmax(single,axis=1)
        Pn=np.zeros_like(P)
        Pn[np.arange(len(A)),labs]=np.maximum(C[np.arange(len(A)),labs],0)
        bestscore=single[np.arange(len(A)),labs]
        h=H[jj,kk]; den=np.maximum(1-h*h,1e-10)
        p=(C[:,jj]-h*C[:,kk])/den
        q=(C[:,kk]-h*C[:,jj])/den
        score=C[:,jj]*p+C[:,kk]*q
        score[(p<=0)|(q<=0)]=-np.inf
        ix=np.argmax(score,axis=1)
        better=score[np.arange(len(A)),ix]>bestscore
        rr=np.flatnonzero(better)
        Pn[rr]=0
        Pn[rr,jj[ix[rr]]]=p[rr,ix[rr]]
        Pn[rr,kk[ix[rr]]]=q[rr,ix[rr]]
        error=A-Pn@V
        mix=np.sum(Pn,axis=1)**2-np.sum((Pn@V)**2,axis=1)
        obj=np.sum(wt*np.sum(error*error,axis=1)+tau*wt*mix)
        if best is None or obj<best[0]:
            best=(obj,Pn.copy(),R.copy(),V.copy())
        P=Pn
        T=P.T@(wt[:,None]*P)
        D=np.diag(P.T@(wt*P.sum(1)))
        Q=(1-tau)*T+tau*D+1e-9*np.eye(K)
        R=np.linalg.solve(Q,P.T@(wt[:,None]*M))
        V=np.linalg.solve(Q,P.T@(wt[:,None]*A))
    obj,P,R,V=best
    error=A-P@V
    rel=np.sqrt(np.sum(wt[:,None]*error**2)/np.sum(wt[:,None]*A**2))
    return P,R,dict(relative_error=float(rel),
                    mixed_rows=int(np.sum(np.count_nonzero(P,axis=1)>1)),
                    objective=float(obj))

def normalize_coordinates(P,R,anchor,importance,target):
    wt=np.asarray(importance)**2
    Q=P.T@(wt[:,None]*P)+1e-8*np.eye(P.shape[1])
    m=np.linalg.solve(Q,P.T@(wt*anchor))
    m=np.maximum(m,.05)
    R=R*(target/m)[:,None]
    P=P*(m/target)[None,:]
    mm=np.full(P.shape[1],target)
    return P,R,mm,anchor-P@mm

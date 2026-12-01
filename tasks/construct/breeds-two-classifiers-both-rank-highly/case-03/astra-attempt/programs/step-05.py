# WHY: Implement a stated, weight-only compression mechanism; no network is evaluated.
import numpy as np
from scipy.optimize import nnls
from pathlib import Path

code = r'''
import numpy as np
from scipy.optimize import nnls

def spatial_metric(coords, rho):
    coords=np.asarray(coords)
    return rho**np.abs(coords[:,None,:]-coords[None,:,:]).sum(2)

def coords(n):
    return np.array([(i-n//2,j-n//2) for i in range(n) for j in range(n)])

def shrink5(w, rho=.85):
    a,b=coords(3),coords(5)
    C=spatial_metric(a,rho)
    cross=rho**np.abs(a[:,None,:]-b[None,:,:]).sum(2)
    T=np.linalg.solve(C,cross)
    v=np.linalg.solve(C,np.ones(9)); v/=v.sum()
    T += np.outer(v, np.ones(25)-T.sum(0))
    return (w.reshape(w.shape[0],w.shape[1],25)@T.T).reshape(w.shape[0],w.shape[1],3,3)

def pool_norm_shift(w, channel_metric, rho):
    # A fixed norm-based surrogate for the omitted 2x2 maximum.
    n,ci,kh,kw=w.shape
    S=np.zeros((4,n,ci,kh+1,kw+1))
    for t,(dy,dx) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        S[t,:,:,dy:dy+kh,dx:dx+kw]=w
    S-=S.mean(0,keepdims=True)
    pos=np.array([(i,j) for i in range(kh+1) for j in range(kw+1)])
    C=spatial_metric(pos,rho)
    Lc=np.linalg.cholesky(channel_metric+1e-10*np.eye(ci))
    Ls=np.linalg.cholesky(C+1e-10*np.eye(len(C)))
    M=np.einsum('tnip,ij,pq->tnjq',S.reshape(4,n,ci,-1),Lc,Ls,optimize=True)
    return 1.188*np.sqrt(np.mean(np.sum(M*M,axis=(2,3)),axis=0))

def metric_rows(w,b,rho=.6,channel_metric=None):
    n,ci,kh,kw=w.shape
    if channel_metric is None: channel_metric=np.eye(ci)
    pos=np.array([(i,j) for i in range(kh) for j in range(kw)])
    C=spatial_metric(pos,rho)
    Lc=np.linalg.cholesky(channel_metric+1e-9*np.eye(ci))
    Ls=np.linalg.cholesky(C+1e-9*np.eye(len(C)))
    M=np.einsum('nip,ij,pq->njq',w.reshape(n,ci,-1),Lc,Ls,optimize=True).reshape(n,-1)
    return np.c_[M,.5*b]

def conic_projection(M, selected, max_terms=3):
    basis=M[selected]
    P=np.zeros((len(M),len(selected)))
    for i in range(len(M)):
        if i in selected:
            P[i,selected.index(i)]=1
            continue
        coeff,_=nnls(basis.T,M[i],maxiter=1000)
        nz=np.flatnonzero(coeff>1e-10)
        if len(nz)>max_terms:
            nz=nz[np.argsort(coeff[nz]*np.linalg.norm(basis[nz],axis=1))[-max_terms:]]
            coeff[:]=0
            coeff[nz]=nnls(basis[nz].T,M[i],maxiter=1000)[0]
        P[i]=coeff
    return P

def compress(w,b,k,fanout,rho=.6,channel_metric=None):
    M=metric_rows(w,b,rho,channel_metric)
    norm=np.maximum(np.linalg.norm(M,axis=1),1e-10)
    cosine=(M@M.T)/np.outer(norm,norm)
    similarity=np.maximum(cosine,0)**2
    importance=(norm*np.maximum(fanout,1e-8))**2
    selected=[]; coverage=np.zeros(len(M))
    for _ in range(k):
        gain=(importance[:,None]*np.maximum(similarity-coverage[:,None],0)).sum(0)
        gain[selected]=-np.inf
        j=int(np.argmax(gain)); selected.append(j)
        coverage=np.maximum(coverage,similarity[:,j])
    P=conic_projection(M,selected)
    # Discrete refinements are scored exclusively by reconstruction of weight rows.
    def err(P,sel):
        return np.sum(fanout[:,None]**2*(M-P@M[sel])**2)
    loss=err(P,selected)
    for sweep in range(2):
        residual=np.sum((M-P@M[selected])**2,axis=1)*fanout**2
        proposals=np.argsort(-residual)[:min(10,len(M)-k)]
        improved=False
        for new in proposals:
            if int(new) in selected: continue
            # Try replacing the least useful, closely aligned representatives.
            candidates=np.argsort(-similarity[new,selected])[:4]
            for q in candidates:
                trial=selected.copy(); trial[int(q)]=int(new)
                Pt=conic_projection(M,trial)
                e=err(Pt,trial)
                if e<loss*(1-1e-7):
                    selected,P,loss=trial,Pt,e
                    improved=True
                    break
        if not improved: break
    denom=np.sum(fanout[:,None]**2*M*M)
    info={"selected":np.array(selected), "relative_weight_error":float(np.sqrt(loss/denom)),
          "projection_mass":P.sum(1), "metric_rows":M}
    return w[selected].copy(),b[selected].copy(),P,info

def fold_input(w,P):
    return np.einsum('oihw,ij->ojhw',w,P,optimize=True)
'''
Path("/work/weight_compression.py").write_text(code)
exec(code)
D=np.load("/work/source_weights.npz")
H=D["t2_fc_w"][:,:96]+2*D["t2_fc_w"][:,96:]
H-=H.mean(0)
R=D["t2_b4_w"].copy()
R[np.arange(96),np.arange(96),1,1]+=1
fan4=np.linalg.norm(H,axis=0)
fan3=np.sqrt(np.einsum('oihw,o->i',R*R,fan4**2))
fan2=np.sqrt(np.einsum('oihw,o->i',D["t2_b3_w"]**2,fan3**2))
fan1=np.sqrt(np.einsum('oihw,o->i',D["t2_b2_w"]**2,fan2**2))
RGB=.9*np.ones((3,3))+.1*np.eye(3)
out={}; P=None
for layer,k,fan in [(1,16,fan1),(2,32,fan2),(3,48,fan3)]:
    w=D[f"t2_b{layer}_w"]; b=D[f"t2_b{layer}_b"].copy()
    C=RGB if layer==1 else .5*np.eye(w.shape[1])
    boost=pool_norm_shift(w,C,.85 if layer==1 else .6)
    b+=boost
    if layer==1:
        w=shrink5(w); cm=RGB; rho=.85
    else:
        w=fold_input(w,P); cm=None; rho=.6
    cw,cb,P,info=compress(w,b,k,fan,rho,cm)
    out[f"c{layer}_w"]=cw;out[f"c{layer}_b"]=cb
    out[f"P{layer}"]=P
    print("layer",layer,"pool norm shifts min/median/max",np.min(boost),np.median(boost),np.max(boost))
    print("selected",info["selected"],"relative weight error",info["relative_weight_error"])
    print("projection mass min/median/max",P.sum(1).min(),np.median(P.sum(1)),P.sum(1).max())
edge=np.outer([7/8,1,7/8],[7/8,1,7/8])
A4=np.einsum('oihw,hw->oi',R,edge)@P
cw,cb,P4,info=compress(A4[:,:,None,None],D["t2_b4_b"],16,fan4)
out["c4_w"]=cw;out["c4_b"]=cb;out["P4"]=P4
print("layer 4 selected",info["selected"],"relative weight error",info["relative_weight_error"])
print("layer 4 projection mass",P4.sum(1))
print("linear head path relative error",np.linalg.norm(H@A4-H@P4@cw[:,:,0,0])/np.linalg.norm(H@A4))
np.savez("/work/compressed_blocks.npz",**out)

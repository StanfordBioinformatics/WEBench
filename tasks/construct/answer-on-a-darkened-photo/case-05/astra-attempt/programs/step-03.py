# WHY: Define weight-only spatial projections and neuron coalescing, then inspect their geometric errors.
import numpy as np
from pathlib import Path
code = r'''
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
'''
Path("/work/weight_design.py").write_text(code)
exec(code)
S=np.load("/work/source_weights.npz")
V=S["fc2_w"]-S["fc2_w"].mean(axis=0,keepdims=True)
importance={}
importance[6]=np.sqrt(np.sum((np.linalg.norm(V,axis=0)[:,None]*S["fc1_w"])**2,axis=0))
importance[5]=importance_back(S["conv6_w"],importance[6])
importance[4]=importance_back(S["conv5_w"],importance[5])
w4=np.zeros((96,96,3,3))
for group in range(4):
    w4[group*24:(group+1)*24,group*24:(group+1)*24]=S["conv4_w"][group*24:(group+1)*24]
w4[np.arange(96),np.arange(96),1,1]+=1
importance[3]=importance_back(w4,importance[4])
importance[2]=importance_back(S["conv3_w"],importance[3])
importance[1]=importance_back(S["conv2_w"],importance[2])
w1=project_axis(S["conv1_w"],[-2,-1,0,1,2],[-1,0,1],3,ell=2.0)
b1=S["conv1_b"]-(2/3)*S["conv1_w"].sum((1,2,3))
A1=metric_conv(w1,b1,ell=2.0,bias_scale=.7,color=True)
M1=np.c_[w1.reshape(32,-1),b1]
P1,R1,info=coalesce(M1,A1,16,importance[1],trials=40,seed=41)
print("c1 weighted parameter reconstruction:",info["relative_error"])
print("c1 cluster sizes:",np.count_nonzero(P1,axis=0))
np.savez("/work/early_stage.npz",P1=P1,c1_w=R1[:,:-1].reshape(16,3,3,3),c1_b=R1[:,-1],
         **{f"importance{i}":importance[i] for i in importance})
print("Created weight-only utility module and first-stage parameters.")

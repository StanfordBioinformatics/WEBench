
import numpy as np
from scipy.linalg import block_diag
from scipy.ndimage import gaussian_filter

LAYERS=["c1","c2","c3","f1","f2"]

def spatial_metric(w, ell, color=1.0):
    # A positive-definite, low-spatial-frequency weighted norm of kernels.
    h,k=w.shape[-2:]
    pos=np.array([(i,j) for i in range(h) for j in range(k)])
    d=((pos[:,None]-pos[None,:])**2).sum(2)
    C=np.exp(-d/(2*ell**2)) if ell>0 else np.eye(h*k)
    eig,V=np.linalg.eigh(C)
    root=(V*np.sqrt(np.maximum(eig,0)))@V.T
    z=w.reshape(w.shape[0],w.shape[1],-1)@root
    if color!=1:
        z=z+(color-1)*z.mean(axis=1,keepdims=True)
    return z.reshape(w.shape[0],-1)

def metric(w,b,ell,color=1.0):
    return np.c_[spatial_metric(w,ell,color),b]

def cluster_rows(z,imp,k):
    # Weighted spherical Ward clustering. All targets are weight vectors.
    n=len(z)
    clusters=[[i] for i in range(n)]
    masses=imp.copy()
    sums=z*imp[:,None]
    cent=z.copy()
    merge_cos=[]
    while len(clusters)>k:
        norms=np.linalg.norm(sums,axis=1)
        dots=sums@sums.T
        joint=np.sqrt(np.maximum(norms[:,None]**2+norms[None,:]**2+2*dots,0))
        loss=norms[:,None]+norms[None,:]-joint
        np.fill_diagonal(loss,np.inf)
        i,j=np.unravel_index(np.argmin(loss),loss.shape)
        if i>j: i,j=j,i
        merge_cos.append(float(dots[i,j]/max(norms[i]*norms[j],1e-30)))
        clusters[i]+=clusters[j]
        sums[i]+=sums[j]
        masses[i]+=masses[j]
        clusters.pop(j)
        sums=np.delete(sums,j,0)
        masses=np.delete(masses,j)
    # Refine assignments against weight centroids (not network behavior).
    labels=np.empty(n,dtype=int)
    for j,ix in enumerate(clusters): labels[ix]=j
    for it in range(50):
        cent=np.array([np.sum(z[labels==j]*imp[labels==j,None],axis=0) for j in range(k)])
        cent/=np.maximum(np.linalg.norm(cent,axis=1,keepdims=True),1e-30)
        new=np.argmax(z@cent.T,axis=1)
        if len(np.unique(new))<k or np.array_equal(new,labels): break
        labels=new
    clusters=[list(np.flatnonzero(labels==j)) for j in range(k)]
    return clusters,merge_cos

def load_union(path):
    D=np.load(path)
    # Remove only the clearly separated, near-initialization-norm conv rows.
    active={}
    for s in ["A","B"]:
        active[s,"c1"]=np.arange(16)
        active[s,"c2"]=np.flatnonzero(np.linalg.norm(D[s+"_c2_W"].reshape(32,-1),axis=1)>.72)
        active[s,"c3"]=np.flatnonzero(np.linalg.norm(D[s+"_c3_W"].reshape(64,-1),axis=1)>.72)
        active[s,"f1"]=np.arange(64)
    net={}
    counts={}
    for li,l in enumerate(LAYERS[:-1]):
        parts=[]
        biases=[]
        for s in ["A","B"]:
            w=D[s+"_"+l+"_W"].copy()
            b=D[s+"_"+l+"_b"].copy()
            ix=active[s,l]
            w=w[ix]; b=b[ix]
            if l!="c1":
                prev=active[s,LAYERS[li-1]]
                if l=="f1": w=w.reshape(len(ix),64,16)[:,prev]
                else: w=w[:,prev]
            parts.append(w); biases.append(b)
        counts[l]=[len(parts[0]),len(parts[1])]
        if l=="c1":
            net[l+"_W"]=np.concatenate(parts)
        else:
            a,b=parts
            w=np.zeros((len(a)+len(b),a.shape[1]+b.shape[1])+a.shape[2:])
            w[:len(a),:a.shape[1]]=a
            w[len(a):,a.shape[1]:]=b
            net[l+"_W"]=w
        net[l+"_b"]=np.concatenate(biases)
    heads=[]
    hb=[]
    for s in ["A","B"]:
        w=D[s+"_f2_W"].copy()
        b=D[s+"_f2_b"].copy()
        # Remove each source's unidentifiable common-logit component.
        heads.append(w-w.mean(0))
        hb.append(b-b.mean())
    net["f2_W"]=block_diag(*heads)
    net["f2_b"]=np.concatenate(hb)
    return net,counts

def downstream_importance(net,l):
    nxt=LAYERS[LAYERS.index(l)+1]
    v=net[nxt+"_W"]
    if nxt=="f1":
        original=np.load("/work/sources.npz")
        active=np.concatenate([np.linalg.norm(original[s+"_f1_W"],axis=1)>1 for s in ["A","B"]])
        v=v[active]
    axes=tuple(i for i in range(v.ndim) if i!=1)
    return np.sqrt(np.sum(v*v,axis=axes))

def simplex_fold(z,cent,labels,neighbors=5):
    from scipy.optimize import minimize
    coeff=np.zeros((len(z),len(cent)))
    for i in range(len(z)):
        sim=cent@z[i]
        ix=np.argsort(sim)[-neighbors:]
        if labels[i] not in ix:
            ix[0]=labels[i]
        Q=cent[ix]@cent[ix].T
        r=cent[ix]@z[i]
        start=np.zeros(len(ix)); start[np.argmax(sim[ix])]=1
        result=minimize(lambda a: .5*a@Q@a-a@r, start,
            jac=lambda a: Q@a-r, method="SLSQP",
            bounds=[(0,1)]*len(ix),
            constraints=[{"type":"eq","fun":lambda a:a.sum()-1,
                          "jac":lambda a:np.ones(len(a))}],
            options={"ftol":1e-12,"maxiter":100})
        a=np.maximum(result.x,0); a/=a.sum()
        coeff[i,ix]=a
    return coeff

def build(path,ells=(1.25,1.0,.75),color=2.,power=1.,spherical=True,refine=True,soft=0,dictionary_steps=0):
    net,counts=load_union("/work/sources.npz")
    report={}
    for l,k,ell in zip(["c1","c2","c3"],[16,32,64],ells):
        w,b=net[l+"_W"],net[l+"_b"]
        x=metric(w,b,ell,color if l=="c1" else 1.)
        norm=np.maximum(np.linalg.norm(x,axis=1),1e-12)
        z=x/norm[:,None]
        imp=(norm*downstream_importance(net,l))**power
        cl,cos=cluster_rows(z,imp,k)
        neww=[]; newb=[]
        U=np.zeros((len(w),k))
        allcos=[]
        for j,ix in enumerate(cl):
            ix=np.array(ix)
            weights=imp[ix]/imp[ix].sum()
            ww=np.tensordot(weights,w[ix]/norm[ix].reshape((-1,)+(1,)*(w.ndim-1)),axes=1)
            bb=np.sum(weights*b[ix]/norm[ix])
            xx=metric(ww[None],np.array([bb]),ell,color if l=="c1" else 1.)[0]
            cn=np.linalg.norm(xx)
            allcos.extend(z[ix]@(xx/max(cn,1e-30)))
            if spherical:
                ww/=cn; bb/=cn
                U[ix,j]=norm[ix]
            else: U[ix,j]=norm[ix]
            neww.append(ww); newb.append(bb)
        net[l+"_W"]=np.array(neww);net[l+"_b"]=np.array(newb)
        if soft:
            cent=metric(net[l+"_W"],net[l+"_b"],ell,color if l=="c1" else 1.)
            cent/=np.linalg.norm(cent,axis=1,keepdims=True)
            labels=np.argmax(U,axis=1)
            fold=simplex_fold(z,cent,labels,neighbors=5)
            if dictionary_steps:
                # The original normalized kernels are the only reconstruction targets.
                original_w=w/norm.reshape((-1,)+(1,)*(w.ndim-1))
                original_b=b/norm
                q=imp.copy()
                q/=q.mean()
                weight_matrix=original_w.reshape(len(w),-1)
                anchor_w=net[l+"_W"].reshape(k,-1).copy()
                anchor_b=net[l+"_b"].copy()
                def objective(cf, cc):
                    return float(np.sum(q[:,None]*(z-cf@cc)**2))
                initial=objective(fold,cent)
                history=[initial]
                for iteration in range(dictionary_steps):
                    gram=fold.T@(q[:,None]*fold)
                    ridge=.1*np.maximum(np.diag(gram),.01)
                    H=gram+np.diag(ridge)
                    rhs=fold.T@(q[:,None]*weight_matrix)+ridge[:,None]*anchor_w
                    optw=np.linalg.solve(H,rhs).reshape(net[l+"_W"].shape)
                    optb=np.linalg.solve(H,fold.T@(q*original_b)+ridge*anchor_b)
                    best=(objective(fold,cent),None,None,None)
                    for step in [1.,.5,.25,.125,.0625]:
                        cw=(1-step)*net[l+"_W"]+step*optw
                        cb=(1-step)*net[l+"_b"]+step*optb
                        cc=metric(cw,cb,ell,color if l=="c1" else 1.)
                        cn=np.maximum(np.linalg.norm(cc,axis=1),1e-12)
                        cw=cw/cn.reshape((-1,)+(1,)*(cw.ndim-1))
                        cb=cb/cn; cc=cc/cn[:,None]
                        value=objective(fold,cc)
                        if value<best[0]: best=(value,cw,cb,cc)
                    if best[1] is None: break
                    net[l+"_W"],net[l+"_b"],cent=best[1:]
                    fold=simplex_fold(z,cent,np.argmax(fold,axis=1),neighbors=5)
                    history.append(objective(fold,cent))
                    if len(history)>2 and history[-2]-history[-1]<1e-7: break
                print("dictionary",l,"weighted kernel error",history[0],"=>",history[-1],
                      "iterations",len(history)-1)
            U=norm[:,None]*((1-soft)*(U>0)+soft*fold)
        nxt=LAYERS[LAYERS.index(l)+1]
        net[nxt+"_W"]=np.einsum("o i ..., i j -> o j ...",net[nxt+"_W"],U,optimize=True)
        sizes=np.array([len(c) for c in cl])
        report[l]=dict(cosine_quantiles=np.percentile(allcos,[0,10,50,90,100]).tolist(),
                       sizes=np.bincount(sizes).tolist(),
                       retained_counts=counts[l])
    D=np.load("/work/sources.npz")
    fn=np.concatenate([np.linalg.norm(D[s+"_f1_W"],axis=1) for s in ["A","B"]])
    keep=np.sort(np.argsort(fn)[-64:])
    net["f1_W"]=net["f1_W"][keep].reshape(64,1024)
    net["f1_b"]=net["f1_b"][keep]
    net["f2_W"]=net["f2_W"][:,keep]
    np.savez(path,**{k:np.asarray(v,dtype=np.float64) for k,v in net.items()})
    return report

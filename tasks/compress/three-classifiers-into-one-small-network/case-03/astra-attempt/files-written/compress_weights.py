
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

from scipy.optimize import nnls

def spatial_metric(kh,kw,rho):
    yy,xx=np.mgrid[:kh,:kw]
    pos=np.c_[yy.ravel(),xx.ravel()]
    dist=np.abs(pos[:,None,:]-pos[None,:,:]).sum(axis=2)
    return rho**dist

def metric_encode(w,delta,rho,rgb=False):
    n,c,h,k=w.shape
    ls=np.linalg.cholesky(spatial_metric(h,k,rho))
    lc=np.linalg.cholesky(.4*np.eye(c)+.6*np.ones((c,c))) if rgb else np.eye(c)
    z=np.einsum("ocp,cd,pq->odq",w.reshape(n,c,-1),lc,ls,optimize=True)
    return np.c_[z.reshape(n,-1),delta],(lc,ls,w.shape[1:])

def metric_decode(f,info):
    lc,ls,shape=info
    c,h,k=shape
    z=f[:,:-1].reshape(len(f),c,h*k)
    w=np.einsum("odq,dc,qp->ocp",z,np.linalg.inv(lc),np.linalg.inv(ls),optimize=True)
    return w.reshape(len(f),c,h,k),f[:,-1]

def spherical_start(f,weight,k,seed):
    rng=np.random.default_rng(seed)
    rn=np.linalg.norm(f,axis=1)
    u=f/np.maximum(rn[:,None],1e-15)
    importance=weight*rn**2
    chosen=[int(rng.choice(len(f),p=importance/importance.sum()))]
    nearest=u@u[chosen[0]]
    for t in range(1,k):
        prob=importance*np.maximum(1-np.maximum(nearest,0)**2,0)
        prob[chosen]=0
        nxt=int(rng.choice(len(f),p=prob/prob.sum()))
        chosen.append(nxt)
        nearest=np.maximum(nearest,u@u[nxt])
    centers=u[chosen].copy()
    prev=None
    for it in range(80):
        cos=u@centers.T
        lab=np.argmax(cos,axis=1)
        if prev is not None and np.array_equal(lab,prev): break
        prev=lab.copy()
        for a in range(k):
            take=(lab==a)
            if take.any():
                v=np.sum(u[take]*importance[take,None],axis=0)
                centers[a]=v/max(np.linalg.norm(v),1e-15)
            else:
                ii=int(np.argmax(importance*(1-np.max(cos,axis=1)**2)))
                centers[a]=u[ii]
    rn_cent=np.zeros(k)
    for a in range(k):
        take=(lab==a)
        rn_cent[a]=(np.sum(importance[take]*rn[take])/np.sum(importance[take])) if take.any() else np.median(rn)
    basis=centers*rn_cent[:,None]
    cos=u@centers.T
    fit=np.maximum(cos,0).max(axis=1)
    score=np.sum(importance*(1-fit**2))/np.sum(importance)
    return basis,score

def sparse_positive_decode(f,basis,sparsity=3):
    n,k=len(f),len(basis)
    d=np.zeros((n,k))
    norms=np.linalg.norm(basis,axis=1)
    norm_basis=basis/np.maximum(norms[:,None],1e-15)
    for i in range(n):
        selected=[]
        residual=f[i].copy()
        for t in range(sparsity):
            corr=norm_basis@residual
            corr[selected]=-np.inf
            idx=int(np.argmax(corr))
            if corr[idx]<=1e-10: break
            selected.append(idx)
            coef,_=nnls(basis[selected].T,f[i],maxiter=100)
            residual=f[i]-coef@basis[selected]
        if selected: d[i,selected]=coef
    return d

def factor_filters(f,weight,k,seed=0,sparsity=3,steps=10):
    weight=weight/max(np.mean(weight),1e-20)
    options=[spherical_start(f,weight,k,seed+7919*r) for r in range(5)]
    basis=min(options,key=lambda t:t[1])[0]
    anchor=basis.copy()
    targetnorm=np.linalg.norm(anchor,axis=1)
    base_energy=np.sum(weight[:,None]*f**2)
    best=None
    history=[]
    for it in range(steps+1):
        d=sparse_positive_decode(f,basis,sparsity)
        err=np.sum(weight[:,None]*(f-d@basis)**2)/base_energy
        history.append(float(err))
        if best is None or err<best[0]:
            best=(float(err),basis.copy(),d.copy())
        if it==steps: break
        gram=d.T@(weight[:,None]*d)
        rhs=d.T@(weight[:,None]*f)
        # A coefficient-space anchor prevents unconstrained basis rotations.
        reg=.08*np.maximum(np.diag(gram),np.mean(np.diag(gram))*.1)
        basis=np.linalg.solve(gram+np.diag(reg+1e-10),rhs+reg[:,None]*anchor)
        basis*=targetnorm[:,None]/np.maximum(np.linalg.norm(basis,axis=1,keepdims=True),1e-15)
    return best[1],best[2],dict(residual=best[0],history=history)

def build_student(models,members=(0,1,2),seed=11,sparsity=3,steps=10):
    models=[models[j] for j in members]
    result={}; details={}; dprev=None
    sizes={1:16,2:32,3:48,4:64}
    rhos={1:.8,2:.65,3:.5,4:.35}
    for layer in range(1,5):
        filters=[]; centers=[]; imp=[]; counts=[]
        for j,m in enumerate(models):
            if layer==1:
                k=np.zeros((32,3,5,5))
                k[:,:,1:4,:]=m["w"][1]
                center=m["b"][1].copy()
                ref=m["mu"][1]
                sens=m["sal"][1]
            elif layer in (2,3):
                source=m["w"][layer]
                n,stride,dil=(32,2,1) if layer==2 else (16,1,2)
                center=m["b"][layer]+dc(source,cov2(n,source.shape[2:],stride,dil))@m["mu"][layer-1]
                k=squash_spatial(source,n,stride,dil)
                k=np.einsum("oihw,ik->okhw",k*m["mu"][layer-1][None,:,None,None],dprev[j],optimize=True)
                ref=m["mu"][layer]
                sens=m["sal"][layer]
            else:
                center=m["tail_center"].copy()
                k=np.einsum("oihw,ik->okhw",m["tail"]*m["mu"][3][None,:,None,None],dprev[j],optimize=True)
                ref=m["mu"][6]
                sens=m["sal"][6]
            filters.append(k/ref[:,None,None,None])
            centers.append(center/ref)
            imp.append(sens*ref**2)
            counts.append(len(ref))
        filt=np.concatenate(filters)
        cent=np.concatenate(centers)
        importance=np.concatenate(imp)
        f,info=metric_encode(filt,cent,rhos[layer],rgb=(layer==1))
        basis,d,stats=factor_filters(f,importance,sizes[layer],seed+layer*100,sparsity,steps)
        w,delta=metric_decode(basis,info)
        if layer==1:
            b=delta
        else:
            n,stride=(32,2) if layer==2 else ((16,1) if layer==3 else (8,1))
            b=delta-dc(w,cov2(n,w.shape[2:],stride))@np.ones(w.shape[1])
        result[f"c{layer}_w"]=w
        result[f"c{layer}_b"]=b
        dprev=np.split(d,np.cumsum(counts)[:-1],axis=0)
        stats.update(dict(basis_metric_norm=np.linalg.norm(basis,axis=1),
                          decoder_row_sums=d.sum(axis=1),
                          decoder_nonzeros=np.count_nonzero(d,axis=1),
                          source_metric_norm=np.linalg.norm(f,axis=1)))
        details[layer]=stats
    fc=np.zeros((10,64)); fb=np.zeros(10)
    for j,m in enumerate(models):
        part=(m["head"]*m["mu"][6][None,:])@dprev[j]
        fc+=part/len(models)
        fb+=(m["head_reference"]-part@np.ones(64))/len(models)
    result["fc_w"]=fc
    result["fc_b"]=fb
    return result,details

def build_hybrid(models,seed=11,sparsity=3,steps=12):
    result={}; details={}; dprev=None
    sizes={1:16,2:32,3:48,4:64}
    rhos={1:.8,2:.65,3:.5,4:.35}
    for layer in range(1,5):
        filters=[]; centers=[]; imp=[]; counts=[]; entries=[]
        for j,m in enumerate(models):
            if layer==1:
                k=np.zeros((32,3,5,5)); k[:,:,1:4,:]=m["w"][1]
                center=m["b"][1].copy()
                ref=m["mu"][1]; sens=m["sal"][1]
                items=[(k,center,ref,sens,None)]
            elif layer in (2,3):
                source=m["w"][layer]
                n,stride,dil=(32,2,1) if layer==2 else (16,1,2)
                center=m["b"][layer]+dc(source,cov2(n,source.shape[2:],stride,dil))@m["mu"][layer-1]
                k=squash_spatial(source,n,stride,dil)
                k=np.einsum("oihw,ik->okhw",k*m["mu"][layer-1][None,:,None,None],dprev[j],optimize=True)
                ref=m["mu"][layer]; sens=m["sal"][layer]
                items=[(k,center,ref,sens,None)]
            else:
                items=[]
                for branch in m["branches"]:
                    k=np.einsum("oihw,ik->okhw",branch["tail"]*m["mu"][3][None,:,None,None],dprev[j],optimize=True)
                    items.append((k,branch["center"],branch["ref"],
                                  branch["sal"]*branch["mix"],branch))
            for k,center,ref,sens,branch in items:
                filters.append(k/ref[:,None,None,None])
                centers.append(center/ref)
                imp.append(sens*ref**2);counts.append(len(ref))
                entries.append((j,branch))
        filt=np.concatenate(filters); cent=np.concatenate(centers)
        importance=np.concatenate(imp)
        f,info=metric_encode(filt,cent,rhos[layer],rgb=(layer==1))
        basis,d,stats=factor_filters(f,importance,sizes[layer],seed+layer*100,sparsity,steps)
        w,delta=metric_decode(basis,info)
        if layer==1: b=delta
        else:
            n,stride=(32,2) if layer==2 else ((16,1) if layer==3 else (8,1))
            b=delta-dc(w,cov2(n,w.shape[2:],stride))@np.ones(w.shape[1])
        result[f"c{layer}_w"]=w;result[f"c{layer}_b"]=b
        dprev=np.split(d,np.cumsum(counts)[:-1],axis=0)
        stats.update(dict(basis_metric_norm=np.linalg.norm(basis,axis=1),
                          decoder_row_sums=d.sum(axis=1),
                          decoder_nonzeros=np.count_nonzero(d,axis=1),
                          source_metric_norm=np.linalg.norm(f,axis=1)))
        details[layer]=stats
    fc=np.zeros((10,64)); fb=np.zeros(10)
    for e,(j,branch) in enumerate(entries):
        part=(branch["fc"]*branch["ref"][None,:])@dprev[e]
        mix=branch["mix"]/len(models)
        fc+=mix*part
        fb+=mix*(branch["fc"]@branch["ref"]+branch["fb"]-part@np.ones(64))
    result["fc_w"]=fc;result["fc_b"]=fb
    # These are coefficient tensors, retained only for auditing/reconstruction.
    audit=dict(last_basis=basis,last_source=f,last_decoder=d,
               last_entries=entries,last_importance=importance)
    return result,details,audit

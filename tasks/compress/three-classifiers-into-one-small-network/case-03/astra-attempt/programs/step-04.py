# WHY: Construct the student using only weighted least-squares between filter
# tensors. All restart selection and refinement are scored by weight residuals.
import os
code=r'''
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
'''
with open("/work/compress_weights.py","a") as f:f.write(code)
import sys, pickle, numpy as np, time
sys.path.insert(0,"/work")
from compress_weights import build_student
with open("/work/weight_preprocess.pkl","rb") as f: models=pickle.load(f)
t=time.time()
student,details=build_student(models)
np.savez("/work/shared_candidate.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in student.items()})
with open("/work/shared_details.pkl","wb") as f:pickle.dump(details,f)
for l,s in details.items():
    print("layer",l,"weight residual",round(s["residual"],4),
          "decoder sums",np.round(np.quantile(s["decoder_row_sums"],[0,.1,.5,.9,1]),3),
          "prototype norms",np.round(np.quantile(s["basis_metric_norm"],[.1,.5,.9]),3))
print("fc norms",np.round(np.linalg.norm(student["fc_w"],axis=1),3))
print("fc bias",np.round(student["fc_b"],3))
print("seconds",round(time.time()-t,2))

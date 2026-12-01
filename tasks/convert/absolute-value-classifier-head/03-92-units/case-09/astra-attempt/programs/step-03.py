# WHY: Build candidates solely by weight-tensor algebra and mean/covariance-based margins.
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
D=np.load("/work/data.npz"); S=np.load("/work/stats.npz")
w,b,a,c=[D[k] for k in ["src_W","src_b","src_A","src_c"]]
mu,cov=S["mean"],S["cov"]
r=np.c_[w,b]; nr=np.linalg.norm(r,axis=1)
u=r/nr[:,None]
_,labels=connected_components(np.abs(u@u.T)>.9995,directed=False)
groups=[np.flatnonzero(labels==j) for j in np.unique(labels)]
moment=np.zeros((129,129))
moment[:128,:128]=cov+np.outer(mu,mu)
moment[:128,128]=moment[128,:128]=mu
moment[128,128]=1
lam,Q=eigh(moment)
root=(Q*np.sqrt(np.maximum(lam,1e-14)))@Q.T
invroot=(Q*(1/np.sqrt(np.maximum(lam,1e-14))))@Q.T
np.savez("/work/moment.npz",moment=moment,root=root,invroot=invroot)

nonlin=[]; cancelled=[]
for ids in groups:
    signs=np.sign(u[ids]@u[ids[0]])
    rr=r[ids]*signs[:,None]
    # The oriented tensor is exactly the local absolute-part coefficient
    # wherever the group's aligned affine forms have a common sign.
    T=a[:,ids]@rr/2
    normcols=a[:,ids]*nr[ids]/2
    cancellation=np.linalg.norm(normcols.sum(axis=1))/np.linalg.norm(normcols,axis=0).sum()
    if len(ids)>1 and cancellation<.02:
        ref=(rr/nr[ids,None]).mean(axis=0)
        resid=rr/nr[ids,None]-ref
        bound=np.linalg.norm(normcols.sum(axis=1))*np.sqrt(ref@moment@ref)
        bound+=np.sum(np.linalg.norm(normcols,axis=0)*
                      np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",resid,moment,resid),0)))
        cancelled.extend(ids.tolist())
        print("Cancelled group",ids.tolist(),"relative column sum",cancellation,
              "absolute-part RMS norm bound",bound)
        continue
    if len(ids)==1:
        v=r[ids[0]].copy(); out=a[:,ids[0]]/2
        residual=0.
    else:
        U,s,Vt=np.linalg.svd(T@root,full_matrices=False)
        v=Vt[0]@invroot
        out=U[:,0]*s[0]
        if np.dot(v,rr[0])<0:
            v=-v; out=-out
        residual=np.linalg.norm(s[1:])
    nonlin.append({"ids":ids.tolist(),"v":v,"out":out})
    if len(ids)>1:
        print("Merged",ids.tolist(),"linear tensor residual",residual)
print("Nonlinear groups after cancellation:",len(nonlin))

m=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
negative=np.flatnonzero(m/sd<-1.5).tolist()
positive=np.flatnonzero(m/sd>2).tolist()
eligible=negative+positive
score={i:float(np.linalg.norm(a[:,i])*sd[i]/(1+abs(m[i]/sd[i]))**4)
       for i in eligible}
fold_count=len(nonlin)-80
ranked=sorted(eligible,key=lambda i:score[i])
folds={
    "margin":ranked[:fold_count],
    "dormant":negative+sorted(positive,key=lambda i:np.linalg.norm(a[:,i])*sd[i])[:fold_count-len(negative)],
    "balanced":[i for i in negative if i not in [32,47,86]]+
               sorted(positive,key=lambda i:np.linalg.norm(a[:,i])*sd[i])[:7],
}
print("Fold count",fold_count,"negative",negative,"positive",positive)
print("Margin ranking",[(i,round(score[i],7)) for i in ranked])

lo,hi=D["box_lo"],D["box_hi"]
def build(name,fold):
    assert len(fold)==fold_count
    fold=set(fold)
    L=a@w/2
    bias=c+a@b/2
    vs=[];ds=[];cs=[]
    for g in nonlin:
        ids=g["ids"]
        if len(ids)==1 and ids[0] in fold:
            i=ids[0]; sign=1 if m[i]>0 else -1
            L+=sign*np.outer(a[:,i],w[i])/2
            bias+=sign*a[:,i]*b[i]/2
        else:
            v=g["v"]
            vs.append(v[:128]);ds.append(v[128]);cs.append(g["out"])
    assert len(vs)==80
    # Each appended preactivation is nonnegative throughout the input box.
    # Therefore these twelve absolute units reproduce Lh exactly.
    shift=-np.minimum(L,0)@hi-np.maximum(L,0)@lo+1
    V=np.vstack([vs,L]); d=np.r_[ds,shift]
    C=np.column_stack([np.array(cs).T,np.eye(12)])
    e=bias-shift
    assert V.shape==(92,128) and C.shape==(12,92)
    np.savez("/work/"+name+".npz",V=V,d=d,C=C,e=e)
    print(name,"fold",sorted(fold),"max parameter",
          max(np.max(np.abs(x)) for x in [V,d,C,e]))
for name,fold in folds.items():
    build(name,fold)
np.savez("/work/design.npz",cancelled=cancelled,
         **{name:np.asarray(fold,dtype=int) for name,fold in folds.items()})
# Supply fixed calibration subsets for EXECUTE; no network is evaluated here.
for j in range(128):
    np.save(f"/work/cal4_{j:03}.npy",D["calibration"][4*j:4*j+4])
for j in range(64):
    np.save(f"/work/cal8_{j:03}.npy",D["calibration"][8*j:8*j+8])

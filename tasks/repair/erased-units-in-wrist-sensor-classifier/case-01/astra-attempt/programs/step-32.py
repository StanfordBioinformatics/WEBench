# WHY: Evaluate Kronecker-covariance completion of missing weight rows, conditioned only on surviving weights.
import numpy as np
I=np.load("/work/initialization.npz")
B=W["W2"];L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L)
act=K[np.linalg.norm(B[K],axis=1)>1]
ff=np.load("/work/init_trace_features.npz");sel=np.isin(ff["groups"],["base","gains","upgram","downgram"])
X=ff["X"][:,:,sel];p=sel.sum()
base=[];res=[]
for j in act:
    k=act[act!=j];xt=X[k].reshape(-1,p)
    co=np.linalg.solve(xt.T@xt+100*np.eye(p),xt.T@B[k].ravel())
    pp=np.einsum("kif,f->ki",X,co);base.append(pp[j]);res.append((k,B[k]-pp[k]))
base=np.array(base)
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
ups=np.load("/work/refined_upstream_kernels.npz")
Gs=list(ups["G"]);gnames=list(ups["names"])
Gs.append(np.load("/work/upstream_smoother.npz")["G"]);gnames.append("original")
hfile=np.load("/work/downstream_kernels.npz")
hnames=["('dD', 40, 'dC', 0)","('dD', 40, 'adapt_half', 0)",
        "('both', 80, 'adapt_half', 0)","('D', 40, 'dC', 0)","('withbias', 43, 'dC', 0)"]
Hs=[hfile["H"][np.flatnonzero(hfile["names"]==hn)[0]] for hn in hnames]
results=[];preds=[];cfgs=[]
for gn,G in zip(gnames,Gs):
    gu,guv=np.linalg.eigh(G);gu=np.maximum(gu,1e-10)
    for hn,H in zip(hnames,Hs):
        items=[]
        for q,j in enumerate(act):
            k,r=res[q]
            hu,hv=np.linalg.eigh(H[np.ix_(k,k)])
            z=hv.T@r@guv;left=H[j,k]@hv
            items.append((hu,z,left))
        for diag in [0,.1,1]:
            gg=gu+diag
            for noise in [.003,.01,.03,.1,.3,1,3,10,30]:
                P=base.copy()
                for q,(hu,z,left) in enumerate(items):
                    filt=gg[None,:]/(np.maximum(hu,1e-10)[:,None]*gg[None,:]+noise)
                    P[q]+=(left@(z*filt))@guv.T
                E=P-B[act]
                sc=(np.sum(E*E)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
                results.append((*sc,gn,hn,diag,noise));preds.append(P);cfgs.append((gn,hn,diag,noise))
print("best raw")
for r in sorted(results)[:14]:print(r)
print("best products")
for r in sorted(results,key=lambda x:x[1])[:14]:print(r)
np.savez("/work/kronecker_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs,dtype=str),act=act)

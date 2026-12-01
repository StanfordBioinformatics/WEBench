# WHY: Validate initialization-anchored completion plus conditional residuals, using weight errors and weight products only.
import numpy as np
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
fdata=np.load("/work/init_trace_features.npz");X=fdata["X"];groups=fdata["groups"]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
S=np.load("/work/upstream_smoother.npz")["S"]
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
Hs={}
for alpha in [0,1,1.2]:
    cc=C-alpha*I["W3"]
    for power in [None,0,.5,1]:
        z=cc.T if power is None else (s[:,None]**power*(v@cc)).T
        H=z@z.T;H/=np.mean(np.diag(H)[act])
        Hs[str((alpha,power))]=H
results=[];preds=[];cfgs=[]
for subset in ["trace","all"]:
    sel=np.isin(groups,["base","gains","upgram","downgram"] if subset=="trace" else np.unique(groups))
    xx=X[:,:,sel]; p=sel.sum()
    for objweight in [0,3,10,30,100]:
        for ridge in [100,1000,10000]:
            baselines=[];residuals=[]
            for j in act:
                k=act[act!=j]
                xt=xx[k].reshape(-1,p);yt=B[k].ravel()
                xf=np.einsum("kif,im->kmf",xx[k],F).reshape(-1,p);yf=(B[k]@F).ravel()
                co=np.linalg.solve(xt.T@xt+objweight*xf.T@xf+ridge*np.eye(p),
                                   xt.T@yt+objweight*xf.T@yf)
                pp=np.einsum("kif,f->ki",xx,co)
                baselines.append(pp[j]);residuals.append((k,B[k]-pp[k]))
            P0=np.array(baselines)
            for hn in ["none"]+list(Hs):
                for lam in ([0] if hn=="none" else [.1,1,10]):
                    P=P0.copy()
                    if hn!="none":
                        H=Hs[hn]
                        for q,j in enumerate(act):
                            k,r=residuals[q]
                            cf=np.linalg.solve(H[np.ix_(k,k)]+lam*np.eye(len(k)),H[k,j])
                            P[q]+=cf@r@S
                    E=P-B[act]
                    raw=np.sum(E*E)/np.sum(B[act]**2)
                    ag=np.sum((E@F)**2)/np.sum((B[act]@F)**2)
                    results.append((raw,ag,subset,objweight,ridge,hn,lam))
                    preds.append(P);cfgs.append((subset,objweight,ridge,hn,lam))
print("best raw")
for r in sorted(results)[:14]:print(r)
print("best products")
for r in sorted(results,key=lambda t:t[1])[:18]:print(r)
np.savez("/work/combined_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs,dtype=str),act=act)

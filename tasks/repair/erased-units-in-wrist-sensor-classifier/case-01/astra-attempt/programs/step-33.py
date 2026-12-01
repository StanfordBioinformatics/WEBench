# WHY: Test nonlinear transfer of initialization-subtracted connection patterns, scored only against held-out weights.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
ft=np.load("/work/init_trace_features.npz");sel=np.isin(ft["groups"],["base","gains","upgram","downgram"])
X=ft["X"][:,:,sel];p=sel.sum()
base=[];res=[];allprior=[]
for j in act:
    k=act[act!=j];xt=X[k].reshape(-1,p)
    co=np.linalg.solve(xt.T@xt+100*np.eye(p),xt.T@B[k].ravel())
    pp=np.einsum("kif,f->ki",X,co)
    base.append(pp[j]);res.append((k,B[k]-pp[k]));allprior.append(pp)
base=np.array(base)
u,s,v=np.linalg.svd(D-I["W4"],full_matrices=False)
dc=C-I["W3"]
gain=np.sum(C*I["W3"],axis=1)/np.sum(I["W3"]**2,axis=1)
ca=C-(.5+.5*gain[:,None])*I["W3"]
variants={"dC":dc,"dCproj":v.T@(v@dc),"adaptproj":v.T@(v@ca)}
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
S=np.load("/work/upstream_smoother.npz")["S"]
results=[];preds=[];cfgs=[]
for vn,Z in variants.items():
    H=Z.T@Z;H/=np.mean(np.diag(H)[act])
    for biaswt in [0,1,2]:
        for width in [.25,.5,1,2,8,100]:
            for reg in [.01,.1,1]:
                pp=[]
                for q,j in enumerate(act):
                    k,r=res[q];zm=Z.mean(0);zs=Z.std(0)
                    rm=r.mean(1);rs=r.std(1)
                    src=(Z[:,k]-zm[k])/zs[k]
                    dst=(r.T-rm)/rs
                    if biaswt:
                        bs=W["b3"]-I["b3"];bt=W["b1"]-I["b1"]
                        src=np.c_[src,biaswt*(bs-bs.mean())/bs.std()]
                        dst=np.c_[dst,biaswt*(bt-bt.mean())/bt.std()]
                    gs=np.exp(-cdist(src,src,"sqeuclidean")/(2*width*src.shape[1]))
                    gt=np.exp(-cdist(dst,src,"sqeuclidean")/(2*width*src.shape[1]))
                    coef=cho_solve(cho_factor(gs+reg*np.eye(320)),(Z[:,j]-zm[j])/zs[j])
                    pred=gt@coef
                    pred*=zs[j]*np.median(rs/zs[k])
                    cc=np.linalg.solve(H[np.ix_(k,k)]+.03*np.eye(len(k)),H[k,j])
                    pred+=cc@rm
                    pp.append(base[q]+pred@S)
                pp=np.array(pp);E=pp-B[act]
                sc=(np.sum(E*E)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
                results.append((*sc,vn,biaswt,width,reg));preds.append(pp);cfgs.append((vn,biaswt,width,reg))
print("best raw",sorted(results)[:12])
print("best products",sorted(results,key=lambda x:x[1])[:12])
np.savez("/work/delta_dictionary_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs,dtype=str),act=act)

# WHY: Test cross-layer connection-pattern transfer, validated solely on withheld W2 entries.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
variants={"raw":C,"proj":v.T@(v@C),"pow05":v.T@(np.sqrt(s)[:,None]*(v@C))}
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
# Fixed weight summaries for estimating a withheld row's scalar mean.
T=np.c_[np.ones(16), C.T@W["b3"], C.sum(0), np.linalg.norm(C,axis=0),
        (v.T@(np.sqrt(s)[:,None]*(v@C))).sum(0)]
T[:,1:]=(T[:,1:]-T[:,1:].mean(0))/T[:,1:].std(0)
def meanpred(j,k):
    tt=T[k]
    return T[j]@np.linalg.solve(tt.T@tt+3*np.eye(tt.shape[1]),tt.T@B[k].mean(1))
results=[];predall=[];configs=[]
for vn,Z in variants.items():
    for biasweight in [0,.5,1,2]:
        for width in [.25,.5,1,2,8,100]:
            for reg in [.01,.1,1]:
                P=[]
                for j in act:
                    k=K[K!=j]
                    zm=Z.mean(0);zs=Z.std(0)
                    bm=B[k].mean(1);bs=B[k].std(1)
                    src=(Z[:,k]-zm[k])/zs[k]
                    dst=(B[k].T-bm)/bs
                    if biasweight:
                        ss=(W["b3"]-W["b3"].mean())/W["b3"].std()
                        tt=(W["b1"]-W["b1"].mean())/W["b1"].std()
                        src=np.c_[src,biasweight*ss]
                        dst=np.c_[dst,biasweight*tt]
                    gs=np.exp(-cdist(src,src,"sqeuclidean")/(2*width*src.shape[1]))
                    gt=np.exp(-cdist(dst,src,"sqeuclidean")/(2*width*src.shape[1]))
                    yc=(Z[:,j]-zm[j])/zs[j]
                    coef=cho_solve(cho_factor(gs+reg*np.eye(320)),yc)
                    p=gt@coef
                    # Estimate missing standard deviation from the outgoing norm above the initialization floor.
                    ns=np.maximum(np.sum(C*C,axis=0)-320/48,0.1)
                    x=np.c_[np.ones(len(k)),ns[k]]
                    fit=np.linalg.solve(x.T@x+np.diag([0,1]),x.T@(B[k].std(1)**2))
                    pst=np.sqrt(max(float(np.array([1,ns[j]])@fit),.001))
                    p=p*pst+meanpred(j,k)
                    P.append(p)
                P=np.array(P);E=P-B[act]
                raw=np.sum(E**2)/np.sum(B[act]**2)
                ag=np.sum((E@F)**2)/np.sum((B[act]@F)**2)
                results.append((raw,ag,vn,biasweight,width,reg));predall.append(P)
                configs.append((vn,biasweight,width,reg))
print("best raw")
for r in sorted(results)[:12]:print(r)
print("best products")
for r in sorted(results,key=lambda a:a[1])[:12]:print(r)
np.savez("/work/dictionary_cv.npz",scores=np.array([r[:2] for r in results]),preds=np.array(predall),
         configs=np.array(configs,dtype=str),act=act)

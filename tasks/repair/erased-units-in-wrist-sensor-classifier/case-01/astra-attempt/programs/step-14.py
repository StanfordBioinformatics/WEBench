# WHY: Evaluate nonlinear completion of weight vectors from downstream-derived weight dictionaries.
import numpy as np
from scipy.linalg import cho_factor,cho_solve
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
Tlist={}
for dname,dd in [("D",D-D.mean(0)),("posD",np.maximum(D,0)),("negD",np.minimum(D,0)),("signD",np.tanh(D/.1))]:
    for cname,cc in [("C",C),("posC",np.maximum(C,0)),("negC",np.minimum(C,0))]:
        tt=(dd@cc).T
        tt=tt-tt.mean(1,keepdims=True)
        Tlist[dname+cname]=tt
results=[];preds=[];configs=[]
for name,T in Tlist.items():
    for sym in [False,True]:
        Q=np.c_[T,-T] if sym else T
        for temp in [.03,.1,.3,1,3]:
            for scale in [.5,1,2,4]:
                P=[]
                for j in act:
                    k=K[K!=j]
                    X=Q[k].T; tar=B[k].T
                    xn=np.linalg.norm(X,axis=1);tn=np.linalg.norm(tar,axis=1)
                    sim=(tar@X.T)/(tn[:,None]*xn[None,:]+1e-12)
                    z=sim/temp;z-=z.max(1,keepdims=True)
                    ww=np.exp(z);ww/=ww.sum(1,keepdims=True)
                    p=scale*tn*(ww@(Q[j]/xn))
                    P.append(p)
                P=np.array(P);E=P-B[act]
                sc=(np.sum(E*E)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
                results.append((*sc,name,sym,temp,scale));preds.append(P);configs.append((name,sym,temp,scale))
print("best raw")
for r in sorted(results)[:12]:print(r)
print("best products")
for r in sorted(results,key=lambda a:a[1])[:12]:print(r)
np.savez("/work/prototype_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(configs,dtype=str),act=act)

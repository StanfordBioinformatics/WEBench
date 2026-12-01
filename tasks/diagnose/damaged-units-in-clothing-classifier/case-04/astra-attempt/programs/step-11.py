# WHY: Compare candidate fault sets by cross-validated regression between weight tensors, not network behavior.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
C=C-C.mean(axis=0,keepdims=True)
U,s,V=np.linalg.svd(C,full_matrices=False)
features={}
for p in [-1,0,1,2]:
    features["Cspec"+str(p)]=(s[:9,None]**p*(V[:9]@B)).T
features["B"]=B.T
features["Bcenter"]=(B-B.mean(axis=1,keepdims=True)).T
features["Bstrong"]=(B*np.abs(B)).T
features["CBstrong"]=(C@(B*np.abs(B))).T
subsets=[np.array([i for i in range(12) if i not in bad]) for bad in combinations(range(12),3)]
bads=list(combinations(range(12),3)); agg=np.zeros(len(bads))
results=[]
for sig in [0,1,2]:
    Y=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A
    Y=Y-Y.mean(axis=1,keepdims=True)
    Y=Y/np.linalg.norm(Y,axis=1,keepdims=True)
    G=Y@Y.T
    for name,F in features.items():
        F=F/np.linalg.norm(F,axis=1,keepdims=True)
        K=F@F.T
        for intercept in [0.,.5]:
            K1=K+intercept
            best=[]
            for t,good in enumerate(subsets):
                Kg=K1[np.ix_(good,good)]; Gg=G[np.ix_(good,good)]
                minval=(1e9,None)
                for lam in [.03,.1,.3,1,3]:
                    Q=np.linalg.inv(Kg+lam*np.eye(9))
                    E=Q/np.diag(Q)[:,None]
                    errs=np.diag(E@Gg@E.T)
                    val=float(errs.mean())
                    if val<minval[0]:minval=(val,lam)
                best.append((minval[0],bads[t],minval[1],t))
            best.sort()
            results.append((sig,name,intercept,best[:12]))
            for rank,(_,bad,lam,t) in enumerate(best[:12]):
                agg[t]+=(12-rank)/12
            if name in ["Cspec0","Cspec1","B","CBstrong"]:
                print("sigma",sig,name,"intercept",intercept,"top",[(round(a,4),b,c) for a,b,c,t in best[:5]])
print("Aggregated rankings:")
for t in np.argsort(-agg)[:30]:
    print(bads[t],round(agg[t],3))
import pickle
with open("/work/weight_loo_results.pkl","wb") as f:pickle.dump(results,f)

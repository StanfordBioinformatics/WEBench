# WHY: Evaluate linear and nonlinear cross-layer weight completion against artificially hidden surviving rows.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/source_weights.npz")
B=D["W2"]; C=D["W3"]; E=D["W4"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
known=np.setdiff1d(np.arange(16),D["lost_units"].astype(int))
rng=np.random.RandomState(16)
masks=[rng.choice(active,4,replace=False) for _ in range(12)]
# Denoise W3 in directions supported by outgoing W4 weights.
F=np.c_[np.ones(320),D["b3"],E.T]
Cs={"raw":C}
for lam in [.01,.1,1,10]:
    R=np.eye(F.shape[1])*lam; R[0,0]=1e-8
    Cs["ridge"+str(lam)]=F@np.linalg.solve(F.T@F+R,F.T@C)
print("W3->W4 Gram correlation",np.corrcoef((C@C.T)[np.triu_indices(320,1)],(E.T@E)[np.triu_indices(320,1)])[0,1])
records=[]
for cname,Cd in Cs.items():
    for scale in [.4,.6,.8,1.0,1.3]:
        Q=Cd*scale
        for mode in ["linear", "kernel"]:
            for reg in ([.01,.1,1,10] if mode=="linear" else [.01,.025,.05,.1,.2,.4,1.]):
                err=den=0.; allp=[]; ally=[]
                for test in masks:
                    keep=np.setdiff1d(known,test)
                    X=B[keep].T
                    mx=Q[:,keep].mean(0); my=Q[:,test].mean(0)
                    if mode=="linear":
                        Z=Q[:,keep]-mx
                        pred=(X-mx)@np.linalg.solve(Z.T@Z+reg*np.eye(len(keep)),Z.T@(Q[:,test]-my))+my
                    else:
                        dist=cdist(X,Q[:,keep],"sqeuclidean")
                        logp=-dist/reg; logp-=logp.max(1,keepdims=True)
                        p=np.exp(logp); p/=p.sum(1,keepdims=True)
                        pred=p@Q[:,test]
                    y=B[test].T
                    err+=np.sum((pred-y)**2); den+=np.sum((y-y.mean(0))**2)
                    allp.append(pred.ravel()); ally.append(y.ravel())
                score=1-err/den
                records.append((score,cname,scale,mode,reg,np.corrcoef(np.concatenate(allp),np.concatenate(ally))[0,1]))
print("best weight completion settings")
for row in sorted(records,reverse=True)[:25]: print(row)
np.savez("/work/dictionary_diagnostics.npz",masks=np.array(masks),records=np.array(records,dtype=str))

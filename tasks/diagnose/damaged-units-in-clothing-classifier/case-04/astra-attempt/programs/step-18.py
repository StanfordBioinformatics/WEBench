# WHY: Select a weight-to-weight reconstruction rule using only held-out healthy-row weight errors.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
C=C-C.mean(axis=0,keepdims=True)
good=np.array([1,2,3,4,7,8,9,10,11]);bad=np.array([0,5,6])
features={}
for alpha in [0,.25,.5,1,2,4,8,100]:
    features["Cposneg"+str(alpha)]=(C@(np.maximum(B,0)+alpha*np.minimum(B,0))).T
features["B"]=B.T
for power in [2,3]:
    features["Cpower"+str(power)]=(C@(np.sign(B)*abs(B)**power)).T
path=np.load("/work/path_kernels.npz")["random_gate_path"]
Gs={}
Ys={}
for sig in [0,1,2,4,6]:
    Y=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A.copy()
    Ys[sig]=Y;Gs[sig]=Y[good]@Y[good].T
kernels={}
for name,F in features.items():
    for normalized in [False,True]:
        Fn=F/np.linalg.norm(F,axis=1,keepdims=True) if normalized else F
        K=Fn@Fn.T
        K=K/np.mean(np.diag(K))
        kernels[name+("_norm" if normalized else "_raw")]=K
kernels["path"]=path/np.mean(np.diag(path))
records={s:[] for s in Gs}
for name,K in kernels.items():
    for intercept in [0,.03,.1,.3,1,3,10]:
        K0=K+intercept
        Kg=K0[np.ix_(good,good)]
        for lam in np.logspace(-4,2,25):
            Q=np.linalg.inv(Kg+lam*np.eye(9))
            E=Q/np.diag(Q)[:,None]
            for sig,G in Gs.items():
                per=np.diag(E@G@E.T)/np.diag(G)
                score=float(per.mean())
                records[sig].append((score,name,intercept,float(lam),per))
for sig,rr in records.items():
    rr.sort(key=lambda t:t[0])
    print("\nSpatial scale",sig)
    for score,name,it,lam,per in rr[:8]:
        print(round(score,4),name,"intercept",it,"ridge",round(lam,6),"per-row",np.round(per,2))
    score,name,it,lam,per=rr[0]
    K=kernels[name]+it
    coef=K[np.ix_(bad,good)]@np.linalg.inv(K[np.ix_(good,good)]+lam*np.eye(9))
    pred=coef@A[good]
    print("best coefficients\n",np.round(coef,3))
    print("predicted norms",np.linalg.norm(pred,axis=1),"means",pred.mean(axis=1),"biases",coef@z["b1"][good])
import pickle
with open("/work/reconstruction_cv.pkl","wb") as f:
    pickle.dump(dict(records=records,kernels=kernels,good=good,bad=bad),f)

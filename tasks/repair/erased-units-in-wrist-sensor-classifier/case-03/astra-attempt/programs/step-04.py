# WHY: Cross-validate weight-to-weight interpolation using only W1, b1, and intact W2 coefficients.
import numpy as np
from scipy.fft import dct
from scipy.linalg import cho_factor, cho_solve
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
Q=np.concatenate([dct(A[:,:48],type=2,norm="ortho",axis=1),
                  dct(A[:,48:],type=2,norm="ortho",axis=1)],axis=1)
print("DCT energy first 12 HR",np.round(np.mean(Q[:,:12]**2,axis=0),4))
print("DCT energy first 12 steps",np.round(np.mean(Q[:,48:60]**2,axis=0),4))
S=np.c_[Q[:,0],Q[:,48],a,np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
print("summary correlation with rows")
print(np.round(np.corrcoef(np.c_[S,B[good].T].T)[:5,5:],3))
Y=B[good].T
rng=np.random.default_rng(118)
splits=np.array_split(rng.permutation(320),4)
features={
 "summary3":S[:,:3],
 "summary5":S,
 "dct3":np.c_[Q[:,:3],Q[:,48:51],a],
 "dct6":np.c_[Q[:,:6],Q[:,48:54],a],
 "dct12":np.c_[Q[:,:12],Q[:,48:60],a],
 "full":np.c_[A,a],
 "full_bias3":np.c_[A,3*a],
}
res=[]
save={}
for name,F0 in features.items():
    for standard in [False,True]:
        F=F0-F0.mean(0)
        if standard: F=F/np.maximum(F.std(0),.02)
        K=F@F.T/F.shape[1]
        diag=np.diag(K)
        dist=np.maximum(diag[:,None]+diag[None,:]-2*K,0)
        for family in ["linear","poly2","poly3","rbf"]:
            for scale in ([.1,.3,1,3] if family=="rbf" else [1.]):
                KK={"linear":K, "poly2":(K+1)**2,"poly3":(K+1)**3,
                    "rbf":np.exp(-dist/(scale*np.median(dist)))}[family]
                KK=KK/(np.trace(KK)/320)
                for ridge in [.01,.1,1,10]:
                    pred=np.zeros_like(Y)
                    for test in splits:
                        train=np.setdiff1d(np.arange(320),test)
                        m=Y[train].mean(0)
                        cf=cho_factor(KK[np.ix_(train,train)]+ridge*np.eye(len(train)),check_finite=False)
                        pred[test]=KK[np.ix_(test,train)]@cho_solve(cf,Y[train]-m,check_finite=False)+m
                    mse=np.mean((pred-Y)**2)/np.mean((Y-Y.mean(0))**2)
                    res.append((mse,name,standard,family,scale,ridge))
                    save[(name,standard,family,scale,ridge)]=pred
print("best overall",sorted(res)[:25])
best=sorted(res)[0]
pred=save[best[1:]]
print("best row r2",good,np.round(1-np.sum((pred-Y)**2,0)/np.sum((Y-Y.mean(0))**2,0),3))
print("best row corr",np.round([np.corrcoef(pred[:,i],Y[:,i])[0,1] for i in range(len(good))],3))
np.savez("/work/upstream_analysis.npz",S=S,Q=Q,pred=pred,good=good)

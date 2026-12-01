# WHY: Test weight-to-weight predictability and norm-balance hypotheses on surviving entries only.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/source_weights.npz")
A=D["W1"]; a=D["b1"]; B=D["W2"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
Y=B[active].T
rng=np.random.RandomState(73); order=rng.permutation(320)
folds=np.array_split(order,4)
def r2(y,p): return 1-np.sum((y-p)**2)/np.sum((y-y.mean(0))**2)
def cv(K,lam):
    pred=np.zeros_like(Y)
    for test in folds:
        train=np.setdiff1d(np.arange(320),test)
        ym=Y[train].mean(0)
        pred[test]=K[np.ix_(test,train)]@np.linalg.solve(K[np.ix_(train,train)]+lam*np.eye(len(train)),Y[train]-ym)+ym
    return r2(Y,pred),np.corrcoef(Y.ravel(),pred.ravel())[0,1],pred
best=(-1,None)
for bw in [0,1,2,4,8]:
    X=np.c_[A,bw*a]
    for norm in [False,True]:
        Z=X/np.linalg.norm(X,axis=1,keepdims=True) if norm else X
        Ks={"linear":Z@Z.T}
        dist=cdist(Z,Z,"sqeuclidean")
        for width in [.25,.5,1,2,4,8]:
            Ks["rbf"+str(width)]=np.exp(-dist/width)
        for typ,K in Ks.items():
            for lam in [.01,.1,1,10]:
                score,c,p=cv(K,lam)
                if score>best[0]:
                    best=(score,(bw,norm,typ,lam,c))
                    np.savez("/work/best_weight_kernel.npz",K=K,pred=p,bw=bw,norm=norm,typ=typ,lam=lam)
    print("bias scale",bw,"best so far",best)
print("best",best)
P=np.load("/work/best_weight_kernel.npz")["pred"]
print("per-unit correlations",np.round([np.corrcoef(Y[:,j],P[:,j])[0,1] for j in range(len(active))],3))
print("per-unit R2",np.round(1-np.sum((Y-P)**2,axis=0)/np.sum((Y-Y.mean(0))**2,axis=0),3))
# Compare incoming summaries with observed outgoing energy, using no input vectors.
E=np.sum(B**2,axis=0)
for name,f in [
    ("L2",np.sum(A*A,axis=1)),("L2+bias",np.sum(A*A,axis=1)+a*a),
    ("L1",np.sum(abs(A),axis=1)),("bias",a),("absbias",abs(a)),
    ("HR_L2",np.sum(A[:,:48]**2,axis=1)),("steps_L2",np.sum(A[:,48:]**2,axis=1))]:
    print(name,"energy corr",np.corrcoef(f,E)[0,1])

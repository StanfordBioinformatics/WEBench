# WHY: Cross-validate weight-to-weight prediction using summary features of W1 and b1 only.
import numpy as np
from scipy.fft import dct
from scipy.spatial.distance import cdist
D=np.load("/work/source_weights.npz"); A=D["W1"]; a=D["b1"]; B=D["W2"]
active=np.array([1,2,3,5,6,7,8,9,11,12]); Y=B[active].T
folds=np.array_split(np.random.RandomState(73).permutation(320),4)
F=[a]
for Q in [A[:,:48],A[:,48:]]:
    T=dct(Q,norm="ortho",axis=1)
    F.extend([Q.mean(1),Q.std(1),abs(Q).mean(1),Q.max(1),Q.min(1),
              np.mean(Q>0,axis=1),np.mean(Q[:,1:]*Q[:,:-1],axis=1)])
    for lo,hi in [(1,4),(4,12),(12,24),(24,48)]:
        F.append(np.linalg.norm(T[:,lo:hi],axis=1))
    F.extend(T[:,:4].T)
F=np.array(F).T
F=(F-F.mean(0))/(F.std(0)+1e-12)
groups={"summary":F,"simple":F[:,[0,1,2,16,17]],
        "raw+summary":np.c_[A/A.std()*0.3,F],
        "raw+simple":np.c_[A/A.std()*0.3,F[:,[0,1,2,16,17]]]}
records=[]
def cv(K,lam):
    P=np.zeros_like(Y)
    for test in folds:
        train=np.setdiff1d(np.arange(320),test)
        mean=Y[train].mean(0)
        P[test]=K[np.ix_(test,train)]@np.linalg.solve(K[np.ix_(train,train)]+lam*np.eye(len(train)),Y[train]-mean)+mean
    score=1-np.sum((P-Y)**2)/np.sum((Y-Y.mean(0))**2)
    return score,P
for name,X in groups.items():
    dist=cdist(X,X,"sqeuclidean")/X.shape[1]
    kernels={"linear":X@X.T/X.shape[1]}
    for width in [.1,.25,.5,1,2,4,8,16]:
        kernels[str(width)]=np.exp(-dist/width)
    for typ,K in kernels.items():
        for lam in [.001,.01,.1,1,10]:
            score,P=cv(K,lam)
            records.append((score,name,typ,lam))
            if score>=max(r[0] for r in records):
                np.savez("/work/summary_weight_kernel.npz",K=K,pred=P,features=F,name=name,typ=typ,lam=lam)
for row in sorted(records,reverse=True)[:15]:print(row)
P=np.load("/work/summary_weight_kernel.npz")["pred"]
print("per unit corr",np.round([np.corrcoef(Y[:,j],P[:,j])[0,1] for j in range(10)],3))
print("per unit R2",np.round(1-np.sum((P-Y)**2,axis=0)/np.sum((Y-Y.mean(0))**2,axis=0),3))

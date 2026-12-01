# WHY: Inspect bias and norm relations among weight tensors, including weight-only leave-one-row-out prediction.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; b=z["b2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]; d=z["b4"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
F=np.c_[np.ones(16),C.T@c,np.tanh(C/.1).T@c,np.tanh(C/.2).T@c,C.sum(0),
        C.T@D.T@d,np.tanh(C/.1).T@D.T@d,np.sum(C*C,axis=0)]
T=np.c_[B@a,b,B.mean(1),B@A[:,:48].sum(1),B@A[:,48:].sum(1)]
print("columns unit,Bb1,b2,Bmean,BHRsum,Bstepssum,Cb3,tanhCb3,Csum,CW4b4")
print(np.round(np.c_[np.arange(16),T,F[:,1:3],F[:,4:6]],4))
print("feature-target correlations",np.round(np.corrcoef(F[good,1:].T,T[good].T)[:7,7:],3))
for target in range(5):
    print("target",target)
    for ff in [[0,1],[0,2],[0,3],[0,2,4],[0,2,6],[0,1,4,7]]:
        pred=[]
        for j in good:
            train=good[good!=j]
            coeff=np.linalg.lstsq(F[train][:,ff],T[train,target],rcond=None)[0]
            pred.append(F[j,ff]@coeff)
        err=np.mean((np.array(pred)-T[good,target])**2)
        r2=1-err/np.var(T[good,target])
        print(ff,round(r2,3))
print("backward bias vectors")
for v,nm in [(B.T@b,"B.Tb2"),(B.T@(C.T@c),"B.TC.Tb3"),(B.T@(np.tanh(C/.1).T@c),"B.TtanhC.Tb3")]:
    print(nm,"b1 corr",np.corrcoef(v,a)[0,1],"cos",v@a/(np.linalg.norm(v)*np.linalg.norm(a)))
print("other layers bias correlations")
print("C b2 vs b3",np.corrcoef(C@b,c)[0,1])
print("D b3 vs b4",np.corrcoef(D@c,d)[0,1])
print("C.T b3 vs b2",np.corrcoef(C[:,good].T@c,b[good])[0,1])
print("D.T b4 vs b3",np.corrcoef(D.T@d,c)[0,1])

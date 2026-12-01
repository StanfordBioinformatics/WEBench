# WHY: Validate smoothing and norm-balance priors against held-out weight entries only.
import numpy as np
from scipy.spatial.distance import cdist
A=W["W1"];B=W["W2"];b=W["b1"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
basic=np.c_[b,A[:,:48].sum(1),A[:,48:].sum(1),
            np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
for name,x in [("norm2",(A*A).sum(1)),("HRnorm2",(A[:,:48]**2).sum(1)),
               ("STnorm2",(A[:,48:]**2).sum(1)),("bias2",b*b)]:
    print("known B squared norm correlation",name,np.corrcoef(x,(B[K]**2).sum(0))[0,1])
fs={}
for n in [1,2,4,8]:
    ff=np.c_[b,A[:,:48].reshape(320,n,48//n).mean(2),
                A[:,48:].reshape(320,n,48//n).mean(2),
                np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
    fs["blocks"+str(n)]=(ff-ff.mean(0))/ff.std(0)
fs["full"]=np.c_[A/.1,b/.2]
results=[]; bestmodels=[]
ids=np.arange(320)
for name,F in fs.items():
    dd=cdist(F,F,"sqeuclidean")/F.shape[1]
    for width in [.25,.5,1,2,4,8,32]:
        G=np.exp(-dd/(2*width))
        for reg in [.003,.01,.03,.1,.3,1,3]:
            P=np.zeros_like(B[act])
            for fold in range(5):
                te=ids%5==fold;tr=~te
                P[:,te]=(G[np.ix_(te,tr)]@np.linalg.solve(G[np.ix_(tr,tr)]+reg*np.eye(tr.sum()),B[act][:,tr].T)).T
            loss=np.sum((P-B[act])**2)/np.sum(B[act]**2)
            results.append((loss,name,width,reg))
            bestmodels.append((loss,name,width,reg,P))
print("best smoothers",sorted(results)[:16])
best=sorted(bestmodels,key=lambda t:t[0])[0]
loss,name,width,reg,P=best
print("best row correlations",[round(np.corrcoef(a,p)[0,1],3) for a,p in zip(B[act],P)])
F=fs[name];dd=cdist(F,F,"sqeuclidean")/F.shape[1];G=np.exp(-dd/(2*width))
s,u=np.linalg.eigh(G);S=(u*(s/(s+reg)))@u.T
np.savez("/work/upstream_smoother.npz",S=S,G=G,F=F,loss=loss,width=width,reg=reg,name=name,cvpred=P)

# WHY: Calibrate a frozen-trunk reference using ridge regression between weight tensors, then inspect the unexplained head-row means.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V,K,b=W["fc1_w"],W["fc2_w"],W["conv6_w"],W["fc1_b"]
n=128; e=np.ones(n)/np.sqrt(n); P=np.eye(n)-np.outer(e,e)
B=A@P
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
tslist=[t for t in product(*[[-1]+g for g in groups]) if t!=(-1,-1,-1)]
Z=np.c_[np.ones(n),A.std(1),V.std(0),V.max(0),V.mean(0),b]
Ffull=K.reshape(n,-1)
Fsum=K.sum(axis=(2,3))
saved={}
for kn,F in [("full",Ffull),("normalized_full",Ffull/np.linalg.norm(Ffull,axis=1)[:,None]),
             ("spatial_sum",Fsum),("normalized_spatial_sum",Fsum/np.linalg.norm(Fsum,axis=1)[:,None])]:
    G=F@F.T
    eig,U=np.linalg.eigh(P@G@P)
    eig=np.maximum(eig,0)
    records=[]
    for lam in np.logspace(-4,2,81):
        H=(U*(eig/(eig+lam)))@U.T+np.outer(e,e)
        err=(A-A@H)/(1-np.diag(H))[None,:]
        records.append((float(np.mean(err**2)),float(lam)))
    mse,lam=min(records)
    print("\nReference",kn,"best ridge",lam,"held-out weight MSE",mse,
          "intercept-only MSE",np.mean((B*n/(n-1))**2))
    for factor in [.3,1,3]:
        l=lam*factor
        pred=B@((U*(1/(eig+l)))@U.T)@P@G@e/np.sqrt(n)
        y=A.mean(1)-pred
        saved[kn+"_"+str(factor)]=y
        Q=np.linalg.qr(Z)[0]
        res=lambda x:x-Q@(Q.T@x)
        yr=res(y)
        for mode,alpha in [("linear",0),("sign",0),("smooth",0),("smooth",.5)]:
            results=[]
            for ts in tslist:
                d=np.zeros(n); q=np.zeros(n)
                S=.5*(1+alpha*np.tanh(V/.07))
                for g,t in zip(groups,ts):
                    if t>=0:
                        dv=V[t]-V[g]
                        d+=(S[g]*dv).sum(0)
                        q+=(S[g]*dv**2).sum(0)
                if mode=="linear":u=d
                elif mode=="sign":u=np.sign(d)
                else:u=d/np.sqrt(d*d+.375*q+1e-20)
                u=res(u)
                cor=float(yr@u/np.linalg.norm(yr)/np.linalg.norm(u))
                results.append((cor,ts))
            results.sort(reverse=True)
            print("ridge factor",factor,mode,alpha,[(round(c,5),t) for c,t in results[:3]])
np.savez("/work/trunk_reference_residuals.npz",**saved)

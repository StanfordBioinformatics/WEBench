# WHY: Use frozen-trunk Gram geometry as an independent reference for candidate head-only weight shifts.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V,K,b=W["fc1_w"],W["fc2_w"],W["conv6_w"],W["fc1_b"]
n=128; P=np.eye(n)-np.ones((n,n))/n; e=np.ones(n)/np.sqrt(n)
B=A@P; GA=B.T@B
ij=np.triu_indices(n,1)
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
tslist=[t for t in product(*[[-1]+g for g in groups]) if t!=(-1,-1,-1)]
Z=np.c_[np.ones(n),A.std(1),V.std(0),V.max(0),V.mean(0),b]
Ffull=K.reshape(n,-1)
Fsum=K.sum(axis=(2,3))
for kn,F in [("full",Ffull),("normalized full",Ffull/np.linalg.norm(Ffull,axis=1)[:,None]),
             ("spatial sum",Fsum),("normalized spatial sum",Fsum/np.linalg.norm(Fsum,axis=1)[:,None])]:
    GK=F@F.T
    X=np.c_[np.ones(len(ij[0])),(P@GK@P)[ij]]
    c=np.linalg.lstsq(X,GA[ij],rcond=None)[0][1]
    r=P@(A.T@A-c*GK)@e
    for control in [False,True]:
        if control:
            Q=np.linalg.qr(np.sqrt(n)*B.T@Z)[0]
            res=lambda x:x-Q@(Q.T@x)
        else:
            res=lambda x:x
        rr=res(r)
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
                if mode=="linear":
                    s=d/np.std(d)
                elif mode=="sign":
                    s=np.sign(d)
                else:
                    s=d/np.sqrt(d*d+.375*q+1e-20)
                pred=res(np.sqrt(n)*B.T@s)
                amp=np.clip(rr@pred/(pred@pred),0,.008)
                loss=np.linalg.norm(rr-amp*pred)**2
                cor=rr@pred/np.linalg.norm(rr)/np.linalg.norm(pred)
                results.append((float(loss),float(amp),float(cor),ts))
            results.sort()
            print(kn,"controls",control,mode,"selectivity",alpha,"baseline",round(float(rr@rr),4))
            print([(round(l,4),round(a,5),round(cor,4),t) for l,a,cor,t in results[:3]])

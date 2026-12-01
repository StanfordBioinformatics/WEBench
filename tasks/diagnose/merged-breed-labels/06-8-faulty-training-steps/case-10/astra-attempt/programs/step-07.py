# WHY: Estimate row offsets from low-rank weight residuals and compare fixed merge-direction signatures.
import numpy as np
from scipy.special import expit, ndtr
from scipy.optimize import minimize_scalar
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
Ac=A-A.mean(1,keepdims=True)
U,s,Vh=np.linalg.svd(Ac,full_matrices=False)
X=np.column_stack([np.ones(128),B.T,np.linalg.norm(B,axis=0),np.max(B,axis=0)])
Q=np.linalg.qr(X)[0]; R=np.eye(128)-Q@Q.T
Ds={}
for smooth in [0,4,7]:
    Z=B.copy() if smooth==0 else B@U[:,:smooth]@U[:,:smooth].T
    Z-=Z.mean(0)
    for gt in [0,1,2,4]:
        G=np.ones_like(Z) if gt==0 else expit(gt*Z/Z.std())
        for rms in [16,64]:
            dirs=[]
            for m in maps:
                E=B[m]-B; mu=(E*G).mean(0)
                var=np.maximum((E**2*G).mean(0)-mu**2,0)
                dirs.append(R@(mu/np.sqrt(mu**2+var/rms+1e-9)))
            Ds[(smooth,gt,rms)]=np.array(dirs)
for k in [0,4,7,9]:
    for shrink in ([0] if k==0 else [0,1]):
        vals=s[:k].copy()
        if shrink:vals=np.sqrt(np.maximum(vals**2-4*128*(1/np.sqrt(128))**2/3,0))
        E=A-(U[:,:k]*vals)@Vh[:k]
        locs={"mean":E.mean(1),
              "q10":(np.quantile(E,.1,axis=1)+np.quantile(E,.9,axis=1))/2,
              "q05":(np.quantile(E,.05,axis=1)+np.quantile(E,.95,axis=1))/2,
              "q02":(np.quantile(E,.02,axis=1)+np.quantile(E,.98,axis=1))/2}
        for sig in [.01,.025]:
            loc=[]
            aa=.088388
            for row in E:
                def loss(t):
                    return -np.log(np.maximum(ndtr((row-t+aa)/sig)-ndtr((row-t-aa)/sig),1e-250)).sum()
                opt=minimize_scalar(loss,bounds=(-.06,.06),method="bounded")
                loc.append(opt.x)
            locs["mle"+str(sig)]=np.array(loc)
        print("\nk",k,"shrink",shrink)
        for nm,r in locs.items():
            rr=R@r
            # Aggregate standardized alignment over the fixed collection of weight signatures.
            corrs=np.array([D@rr/(np.linalg.norm(D,axis=1)*np.linalg.norm(rr)) for D in Ds.values()])
            score=corrs.mean(0)
            ix=np.argsort(score)[-5:][::-1]
            print(nm,"sd",round(rr.std(),4),"top",[(tuple(names[i]),round(score[i],3)) for i in ix])
        if k==7 and shrink==1:
            np.savez("/work/robust_offsets.npz",**locs,U=U,s=s,Vh=Vh)

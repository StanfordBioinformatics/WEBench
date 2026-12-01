# WHY: Compare the distribution-aware decomposition's offsets with weight-derived merge directions.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
for k in [6,8,10]:
    f=np.load(f"/work/head_decomp_{k}.npz");P=f["P"];r=f["r"]
    for basis in ["B","P"]:
        for extra in [0,1]:
            X=np.column_stack([np.ones(128),B.T if basis=="B" else P])
            if extra:X=np.column_stack([X,np.linalg.norm(B,axis=0),B.max(0),np.linalg.norm(A,axis=1)])
            Q=np.linalg.qr(X)[0];R=np.eye(128)-Q@Q.T;rr=R@r
            res=[]
            for gt in [0,1,2,4]:
                for shift in [0,.005]:
                    for neff in [16,64]:
                        sc=[]
                        for m in maps:
                            ct=np.bincount(m,minlength=12)
                            sh=np.where(ct==0,-shift,np.where(ct>1,shift,0.))
                            BB=B-sh[:,None]
                            G=np.ones_like(BB) if gt==0 else expit(gt*(BB-BB.mean(0))/BB.std())
                            E=BB[m]-BB;mu=(G*E).mean(0)
                            var=np.maximum((G*E**2).mean(0)-mu**2,0)
                            d=R@(mu/np.sqrt(mu**2+var/neff+1e-9))
                            sc.append(rr@d/(np.linalg.norm(rr)*np.linalg.norm(d)))
                        res.append(sc)
            sc=np.mean(res,axis=0);ix=np.argsort(sc)[-5:][::-1]
            print(k,basis,extra,[(tuple(names[i]),round(sc[i],3)) for i in ix])

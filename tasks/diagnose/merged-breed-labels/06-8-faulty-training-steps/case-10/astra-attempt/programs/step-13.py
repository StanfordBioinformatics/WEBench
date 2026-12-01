# WHY: Isolate fc1 row offsets from its row-centered learned subspace, then compare fixed weight-derived merge signatures.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
ro=np.load("/work/robust_offsets.npz")
U=ro["U"]
rs={"mean":A.mean(1),"robust":(ro["q05"]+ro["q02"]+ro["mle0.01"]+ro["mle0.025"])/4}
out=[]
for k in [4,6,7,8,10,12]:
    for nuisance in [0,1]:
        X=np.column_stack([np.ones(128),U[:,:k]])
        if nuisance:X=np.column_stack([X,np.linalg.norm(B,axis=0),B.max(0),np.linalg.norm(A,axis=1)])
        Q=np.linalg.qr(X)[0]
        R=np.eye(128)-Q@Q.T
        for rn,r in rs.items():
            rr=R@r
            scores=[]
            for gt in [0,1,2,4]:
                for shift in [0,.005]:
                    for neff in [16,64]:
                        sc=[]
                        for m in maps:
                            ct=np.bincount(m,minlength=12)
                            sh=np.where(ct==0,-shift,np.where(ct>1,shift,0.))
                            BB=B-sh[:,None]
                            G=np.ones_like(BB) if gt==0 else expit(gt*(BB-BB.mean(0))/BB.std())
                            E=BB[m]-BB;mu=(E*G).mean(0)
                            var=np.maximum((E**2*G).mean(0)-mu**2,0)
                            d=R@(mu/np.sqrt(mu**2+var/neff+1e-9))
                            sc.append(np.dot(rr,d)/(np.linalg.norm(rr)*np.linalg.norm(d)))
                        scores.append(sc)
            score=np.mean(scores,axis=0)
            ix=np.argsort(score)[-5:][::-1]
            print("k",k,"nuisance",nuisance,rn,"sd",round(rr.std(),5),
                  [(tuple(names[i]),round(score[i],3)) for i in ix])
            out.append((k,nuisance,rn,score))
np.savez("/work/latent_offset_scores.npz",scores=np.array([t[3] for t in out]),names=names,
         params=np.array([t[:3] for t in out],dtype=str))

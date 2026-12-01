# WHY: Test candidate-specific subtraction of bounded Adam-scale shifts using only head weights and weight-offset statistics.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]; bias=z["fc1_b"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
ro=np.load("/work/robust_offsets.npz")
U=ro["U"]
r=(ro["q05"]+ro["q02"]+ro["mle0.01"]+ro["mle0.025"])/4
for nuisance in [0,1,2]:
    X=np.column_stack([np.ones(128),B.T])
    if nuisance>=1:X=np.column_stack([X,np.linalg.norm(B,axis=0),B.max(0)])
    if nuisance>=2:X=np.column_stack([X,np.linalg.norm(A,axis=1),np.abs(B-B.mean(0)).mean(0)])
    Q=np.linalg.qr(X)[0]; R=np.eye(128)-Q@Q.T
    rr=R@r; rb=R@bias
    for shift in [0,.003,.005,.007]:
        corrs=[];bcorrs=[]
        for smooth in [0,7]:
            for gt in [0,1,2,4]:
                for rms in [16,64]:
                    score=[];bscore=[]
                    for m in maps:
                        counts=np.bincount(m,minlength=12)
                        sh=np.where(counts==0,-shift,np.where(counts>1,shift,0.))
                        BB=B-sh[:,None]
                        Z=BB.copy() if smooth==0 else BB@U[:,:smooth]@U[:,:smooth].T
                        Z-=Z.mean(0)
                        G=np.ones_like(Z) if gt==0 else expit(gt*Z/Z.std())
                        E=BB[m]-BB;mu=(E*G).mean(0)
                        var=np.maximum((E**2*G).mean(0)-mu**2,0)
                        d=R@(mu/np.sqrt(mu**2+var/rms+1e-9))
                        score.append(np.dot(rr,d)/(np.linalg.norm(rr)*np.linalg.norm(d)))
                        bscore.append(np.dot(rb,d)/(np.linalg.norm(rb)*np.linalg.norm(d)))
                    corrs.append(score);bcorrs.append(bscore)
        score=np.mean(corrs,axis=0);bs=np.mean(bcorrs,axis=0)
        ix=np.argsort(score)[-8:][::-1]
        print("nuisance",nuisance,"shift",shift,[(tuple(names[i]),round(score[i],3),round(bs[i],3)) for i in ix])
        if nuisance==1 and shift==.005:
            np.savez("/work/offset_scores.npz",score=score,bscore=bs,names=names)

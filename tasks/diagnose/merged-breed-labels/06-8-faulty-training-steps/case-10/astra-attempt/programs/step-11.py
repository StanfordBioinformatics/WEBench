# WHY: Compare weight-only, elementwise merge-direction templates against fc1 residuals, including column-varying structure.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
X=np.column_stack([np.ones(128),B.T,np.linalg.norm(B,axis=0),B.max(0)])
Qx=np.linalg.qr(X)[0]
def left_res(T):return T-Qx@(Qx.T@T)
ER=left_res(A); ERc=ER-ER.mean(1,keepdims=True)
results=[]; params=[]
for qform in ["product","ls"]:
    if qform=="product": K=B@A
    else:K=np.linalg.lstsq(np.column_stack([np.ones(128),B.T]),A,rcond=None)[0][1:]
    K-=K.mean(0)
    K/=K.std()
    for fscale in [.3,.7,1.5]:
        F=np.exp(fscale*K)
        F/=F.mean(0,keepdims=True)
        for gscale in [0,1,3]:
            G=np.ones_like(B) if not gscale else expit(gscale*(B-B.mean(0))/B.std())
            for shift in [0,.005]:
                for neff in [16,64]:
                    sc=[];scrow=[];scall=[]
                    for m in maps:
                        ct=np.bincount(m,minlength=12)
                        sh=np.where(ct==0,-shift,np.where(ct>1,shift,0.))
                        BB=B-sh[:,None]
                        E=BB[m]-BB
                        mu=(E*G).T@F/12
                        second=(E**2*G).T@(F**2)/12
                        var=np.maximum(second-mu**2,0)
                        d=mu/np.sqrt(mu**2+var/neff+1e-10)
                        d=left_res(d)
                        dc=d-d.mean(1,keepdims=True)
                        sc.append(np.sum(ERc*dc)/(np.linalg.norm(ERc)*np.linalg.norm(dc)))
                        scrow.append(np.corrcoef(ER.mean(1),d.mean(1))[0,1])
                        scall.append(np.sum(ER*d)/(np.linalg.norm(ER)*np.linalg.norm(d)))
                    results.append(np.array([sc,scrow,scall]));params.append((qform,fscale,gscale,shift,neff))
    recent=np.array(results[-36:])
    # Rank each of the three complementary weight statistics separately.
    print("\n",qform)
    for ci,label in enumerate(["column-varying","rowmeans","all"]):
        av=recent[:,ci,:].mean(0);ix=np.argsort(av)[-10:][::-1]
        print(label,[(tuple(names[i]),round(av[i],4)) for i in ix])
results=np.array(results)
np.savez("/work/entrywise_scores.npz",results=results,names=names,params=np.array(params,dtype=str))
print("\nIndividual column-varying templates")
for i in [0,8,16,24,32,40,48,56,64,71]:
    sc=results[i,0];ix=np.argsort(sc)[-4:][::-1]
    print(params[i],[(tuple(names[j]),round(sc[j],4)) for j in ix])

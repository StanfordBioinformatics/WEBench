# WHY: Evaluate coefficient-wise kernel reconstruction errors using intact weights, including bias and spectral bands.
import numpy as np,json
Z=np.load("/work/reconstruction_data.npz");X=np.load("/work/extra_features.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
Fs={n:Z["F_"+n] for n in ["B","dB","CB","dCB","ECB","EdCB","CdB"]}
Fs["CBwhite"]=X["F_CB_Bwhite0.5"]
Fs["ECBwhite"]=X["F_ECB_Bwhite0.5"]
cols=[0,1,2,3,4,5,48,49,50,51,52,53,96]
groups={"HRlow":list(range(6)),"StepLow":list(range(48,54)),
        "HRmid":list(range(6,16)),"StepMid":list(range(54,64)),
        "HRhigh":list(range(16,48)),"StepHigh":list(range(64,96))}
best={str(c):[] for c in cols};best.update({g:[] for g in groups})
for name,F in Fs.items():
    H=F.T@F
    for norm in [False,True]:
        G=H/np.sqrt(np.outer(np.diag(H),np.diag(H))) if norm else H
        ev,U=np.linalg.eigh(G)
        for power in [.5,1,2]:
            K=(U*np.maximum(ev,1e-12)**power)@U.T;K/=np.mean(np.diag(K))
            for lam in [.001,.01,.03,.1,.3,1,3,10]:
                P=np.zeros((12,9))
                for j in range(12):
                    tr=good[good!=j]
                    coef=np.linalg.solve(K[np.ix_(tr,tr)]+lam*np.eye(len(tr)),K[tr,j])
                    P[j,np.searchsorted(good,tr)]=coef
                base=P@A[good];own=A0-P@A0[good]
                for alpha in [0,.5,1,1.5,2,3]:
                    pred=base+alpha*own
                    err=pred[good]-A[good]
                    meta=(name,norm,power,lam,alpha)
                    for col in cols:
                        loss=float(np.mean(err[:,col]**2))
                        rr=best[str(col)]
                        if len(rr)<10 or loss<rr[-1][0]:
                            rr.append((loss,meta,pred[:,col].tolist()))
                            rr.sort(key=lambda r:r[0]);del rr[10:]
                    for gn,ix in groups.items():
                        loss=float(np.mean(err[:,ix]**2))
                        rr=best[gn]
                        if len(rr)<10 or loss<rr[-1][0]:
                            rr.append((loss,meta))
                            rr.sort(key=lambda r:r[0]);del rr[10:]
for col in cols:
    print("Coefficient",col,[(r[0],r[1],np.array(r[2])[bad].round(4).tolist()) for r in best[str(col)][:3]])
for gn in groups:print(gn,best[gn][:3])
json.dump(best,open("/work/coefficient_kernel_cv.json","w"))

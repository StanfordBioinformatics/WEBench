# WHY: Cross-validate combined spectral and downstream weight models, including low-rank affine weight regressions.
import numpy as np,sys,json
sys.path.insert(0,"/work")
from spectral_model import spectral_prior
Z=np.load("/work/reconstruction_data.npz")
A=Z["A"]; A0=Z["A0"]; good=Z["good"]; bad=Z["bad"]
w=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
priors={}
for bw in [1,2,4,8]:
    priors[bw]={}
    for j in list(good)+[-1]:
        train=good if j==-1 else good[good!=j]
        priors[bw][j]=spectral_prior(train,bw,.01,False,False)
records=[]
for name in ["CB","dCB","ECB","EdCB","dB"]:
    F=Z["F_"+name]; H=F.T@F
    for normalized in [False,True]:
        G=H/np.sqrt(np.outer(np.diag(H),np.diag(H))) if normalized else H
        ev,U=np.linalg.eigh(G)
        for power in [.5,1,2]:
            K=(U*np.maximum(ev,1e-12)**power)@U.T
            K/=np.mean(np.diag(K))
            for intercept in [0,1,10]:
                KK=K+intercept*np.ones((12,12))
                for lam in [.01,.1,.3,1,3,10]:
                    for bw in priors:
                        pred=np.zeros_like(A)
                        for j in good:
                            tr=good[good!=j]; prior=priors[bw][j]
                            coef=np.linalg.solve(KK[np.ix_(tr,tr)]+lam*np.eye(8),KK[tr,j])
                            pred[j]=prior[j]+coef@(A[tr]-prior[tr])
                        err=pred[good]-A[good]
                        records.append((float(np.mean(err**2@w)),name,normalized,power,intercept,lam,bw,
                                        float(np.mean(err[:,[0,48]]**2)),float(np.mean(err[:,[1,2,3,49,50,51]]**2)),
                                        float(np.mean(err[:,96]**2))))
records.sort()
print("Best combined models: score,name,normalized,power,constantkernel,ridge,prior bandwidth, DC,shape,bias")
for r in records[:15]:print(r)
json.dump(records,open("/work/combined_cv.json","w"))
# Direct low-rank affine relation for the modality sums.
F=Z["F_ECB"]; u,s,vt=np.linalg.svd(F,full_matrices=False)
T=vt.T*s; T/=np.sqrt(np.mean(T[good]**2,axis=0))
ranks=[1,2,3,4,5]
rr=[]
for rank in ranks:
    for own in [False,True]:
        for intercept in [False,True]:
            for lam in [.001,.01,.1,.3,1,3,10]:
                pred=np.zeros((12,2))
                for m,col in enumerate([0,48]):
                    X=T[:,:rank]
                    if own:X=np.c_[X,A0[:,col]/np.std(A0[good,col])]
                    if intercept:X=np.c_[X,np.ones(12)]
                    for j in good:
                        tr=good[good!=j]
                        co=np.linalg.solve(X[tr].T@X[tr]+lam*np.eye(X.shape[1]),X[tr].T@A[tr,col])
                        pred[j,m]=X[j]@co
                    co=np.linalg.solve(X[good].T@X[good]+lam*np.eye(X.shape[1]),X[good].T@A[good,col])
                    pred[bad,m]=X[bad]@co
                rr.append((float(np.mean((pred[good]-A[good][:,[0,48]])**2)),rank,own,intercept,lam,pred[bad].tolist()))
rr.sort()
print("Best DC regressions: error,rank,own-init,intercept,ridge,predictions[0,2,9]")
for r in rr[:15]:print(r)
json.dump(rr,open("/work/DC_cv.json","w"))

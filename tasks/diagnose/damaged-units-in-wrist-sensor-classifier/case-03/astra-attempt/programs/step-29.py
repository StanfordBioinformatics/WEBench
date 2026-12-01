# WHY: Inspect weight-only bias reconstructions and cross-validate additional whitened-product priors.
import numpy as np,json,sys
sys.path.insert(0,"/work")
from spectral_model import spectral_prior
Z=np.load("/work/reconstruction_data.npz");X=np.load("/work/extra_features.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Bias kernel forecasts")
for name,norm,power,lam,alpha in [("dCB",True,2,.001,1.5),("CB",True,2,.001,1.5),("dCB",True,2,.03,1.5),("CB",False,1,.1,1)]:
    F=Z["F_"+name];H=F.T@F
    if norm:H/=np.sqrt(np.outer(np.diag(H),np.diag(H)))
    ev,U=np.linalg.eigh(H);K=(U*np.maximum(ev,1e-12)**power)@U.T
    K/=np.mean(np.diag(K))
    co=np.linalg.solve(K[np.ix_(good,good)]+lam*np.eye(9),(A-alpha*A0)[good])
    pred=alpha*A0+K[:,good]@co
    print(name,norm,power,lam,alpha,pred[bad,96])
w=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
priors={j:spectral_prior(good if j==-1 else good[good!=j],4,.01,False,False) for j in list(good)+[-1]}
recs=[]
for key in X.files:
    if not key.startswith("F_"):continue
    F=X[key];H=F.T@F
    for norm in [False,True]:
        G=H/np.sqrt(np.outer(np.diag(H),np.diag(H))) if norm else H
        ev,U=np.linalg.eigh(G)
        for power in [.5,1,2]:
            K=(U*np.maximum(ev,1e-12)**power)@U.T;K/=np.mean(np.diag(K))
            for lam in [.01,.1,.3,1,3,10]:
                for constant in [0,1]:
                    KK=K+constant
                    out=np.zeros_like(A)
                    for j in good:
                        tr=good[good!=j];prior=priors[j]
                        coef=np.linalg.solve(KK[np.ix_(tr,tr)]+lam*np.eye(8),KK[tr,j])
                        out[j]=prior[j]+coef@(A[tr]-prior[tr])
                    err=out[good]-A[good]
                    recs.append((float(np.mean(err**2@w)),key,norm,power,lam,constant,
                                 float(np.mean(err[:,[0,48]]**2)),float(np.mean(err[:,[1,2,3,49,50,51]]**2))))
recs.sort()
print("Whitened product CV")
for r in recs[:12]:print(r)
json.dump(recs,open("/work/white_cv.json","w"))

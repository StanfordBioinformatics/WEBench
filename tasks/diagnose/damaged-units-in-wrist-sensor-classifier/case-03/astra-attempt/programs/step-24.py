# WHY: Use weight-derived affine descriptors to cross-validate reconstruction of modality-average weights.
import numpy as np,json,itertools
Z=np.load("/work/reconstruction_data.npz"); Xtra=np.load("/work/extra_features.npz")
D=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
A=Z["A"]; A0=Z["A0"]; good=Z["good"]; bad=Z["bad"]
F=Z["F_ECB"]; _,s,vt=np.linalg.svd(F,full_matrices=False)
pcs=vt.T*s
_,ss,vv=np.linalg.svd(Z["F_CB"],full_matrices=False)
pcs2=vv.T*ss
B=D["W2"];dB=B-I["W2"]
features={
 "pc1":pcs[:,0],"pc2":pcs[:,1],"pc3":pcs[:,2],
 "cbpc1":pcs2[:,0],"cbpc2":pcs2[:,1],
 "B_aff":Xtra["B_affine"],"CB_aff":Xtra["CB_affine"],"ECB_aff":Xtra["ECB_affine"],
 "B_bcos":Xtra["B_biascos"],"CB_bcos":Xtra["CB_biascos"],"ECB_bcos":Xtra["ECB_biascos"],
 "dBnorm":np.linalg.norm(dB,axis=0),"Bnorm":np.linalg.norm(B,axis=0),
 "Bmean":B.mean(0),"dBmean":dB.mean(0),
 "dBbias":dB.T@(D["b2"]-I["b2"]),
 "B0bias":I["W2"].T@(D["b2"]-I["b2"]),
 "initHR":A0[:,0],"initSteps":A0[:,48],"initBias":A0[:,96],
}
sets=[("pc1",x) for x in features if x!="pc1"]
sets += [("pc1","pc2",x) for x in ["B_aff","B_bcos","initHR","initSteps","initBias","dBnorm","B0bias"]]
sets += [("pc1","B_aff",x) for x in ["initHR","initSteps","initBias","dBnorm","B0bias"]]
records=[]
for names in sets:
    X=np.stack([features[n] for n in names],axis=1)
    X=(X-X[good].mean(0))/np.maximum(X[good].std(0),1e-10)
    X=np.c_[X,np.ones(12)]
    for lam in [.001,.01,.03,.1,.3,1,3,10]:
        pred=np.zeros((12,2))
        for j in good:
            tr=good[good!=j]
            reg=lam*np.eye(X.shape[1]);reg[-1,-1]=lam*.01
            co=np.linalg.solve(X[tr].T@X[tr]+reg,X[tr].T@A[tr][:,[0,48]])
            pred[j]=X[j]@co
        reg=lam*np.eye(X.shape[1]);reg[-1,-1]=lam*.01
        co=np.linalg.solve(X[good].T@X[good]+reg,X[good].T@A[good][:,[0,48]])
        pred[bad]=X[bad]@co
        err=pred[good]-A[good][:,[0,48]]
        records.append((float(np.mean(err**2)),names,lam,float(np.mean(err[:,0]**2)),float(np.mean(err[:,1]**2)),pred[bad].tolist()))
records.sort()
print("Best DC models: MSE, descriptors, ridge, HR-MSE, steps-MSE, missing predictions")
for r in records[:20]:print(r)
print("Best model per two-feature descriptor")
for names in sets:
    if len(names)==2:print(min((r for r in records if r[1]==names),key=lambda r:r[0]))
np.savez("/work/scalar_descriptors.npz",**features)
json.dump(records,open("/work/affine_DC_cv.json","w"))

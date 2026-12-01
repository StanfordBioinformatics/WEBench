# WHY: Analyze and cross-validate individual low-frequency parameter predictions from initialization and weight descriptors.
import numpy as np,json,itertools
Z=np.load("/work/reconstruction_data.npz");S=np.load("/work/scalar_descriptors.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
features={k:S[k] for k in S.files}
for nm in ["CB","dCB","ECB"]:
    _,s,vt=np.linalg.svd(Z["F_"+nm],full_matrices=False)
    for k in range(6):features[nm+"PC"+str(k+1)]=vt[k]*s[k]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
cols=[0,1,2,3,4,5,48,49,50,51,52,53,96]
fnames=["ECBPC"+str(k+1) for k in range(6)]+["CBPC"+str(k+1) for k in range(4)]+["B_aff","B0bias"]
print("Correlations: own-init,"+",".join(fnames))
for col in cols:
    print(col,[round(np.corrcoef(A[good,col],A0[good,col])[0,1],2)]+[round(np.corrcoef(A[good,col],features[n][good])[0,1],2) for n in fnames])
records={}
candidate_names=[()] + [(n,) for n in fnames]
candidate_names += [(fnames[i],fnames[j]) for i in range(6) for j in range(i+1,6)]
for col in cols:
    rr=[]
    for names in candidate_names:
        for own in [False,True]:
            if not names and not own:continue
            base=np.stack([features[n] for n in names],axis=1) if names else np.empty((12,0))
            if own:base=np.c_[base,A0[:,col]]
            sd=np.maximum(base[good].std(0),1e-8)
            X=np.c_[(base-base[good].mean(0))/sd,np.ones(12)]
            for ridge in [.1,.3,1,3,10]:
                pred=np.zeros(12)
                for j in good:
                    tr=good[good!=j]
                    reg=ridge*np.eye(X.shape[1]);reg[-1,-1]=ridge*.01
                    coef=np.linalg.solve(X[tr].T@X[tr]+reg,X[tr].T@A[tr,col])
                    pred[j]=X[j]@coef
                reg=ridge*np.eye(X.shape[1]);reg[-1,-1]=ridge*.01
                coef=np.linalg.solve(X[good].T@X[good]+reg,X[good].T@A[good,col])
                pred[bad]=X[bad]@coef
                rr.append((float(np.mean((pred[good]-A[good,col])**2)),names,own,ridge,pred[bad].tolist()))
    rr.sort()
    records[col]=rr
    print("Coefficient",col,"best",rr[:3])
json.dump(records,open("/work/coefficient_cv.json","w"))

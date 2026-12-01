# WHY: Cross-validate weight-Gram completion using only incoming and downstream parameter matrices.
import numpy as np,json
Z=np.load("/work/reconstruction_data.npz");X=np.load("/work/extra_features.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
Fs={k[2:]:Z[k] for k in Z.files if k.startswith("F_")}
Fs.update({k[2:]:X[k] for k in X.files if k.startswith("F_")})
evalw=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
records=[]
for name,F in Fs.items():
    H=F.T@F
    for power in [.5,1,2]:
        ev,U=np.linalg.eigh(H);K=(U*np.maximum(ev,1e-12)**power)@U.T
        K/=np.mean(np.diag(K))
        for bandwidth in [1,3,10,1000]:
            w=np.r_[1/(1+(np.arange(48)/bandwidth)**2),1/(1+(np.arange(48)/bandwidth)**2),1/48]
            root=np.sqrt(w);Y=A*root;Y0=A0*root
            for ridge in [.01,.1,.3,1,3]:
                for init in [0,1]:
                    pred=np.zeros_like(A)
                    for j in good:
                        tr=good[good!=j]
                        G=Y[tr]@Y[tr].T
                        G0=Y0[tr]@Y0[tr].T
                        off=np.triu_indices(len(tr),1)
                        xx=np.c_[K[np.ix_(tr,tr)][off],np.ones(len(off[0]))]
                        yy=(G-init*G0)[off]
                        co=np.linalg.lstsq(xx,yy,rcond=None)[0]
                        target=co[0]*K[j,tr]+co[1]+init*(Y0[j]@Y0[tr].T)
                        prior=Y0[j]
                        lam=ridge*np.mean(np.diag(G))
                        delta=np.linalg.solve(G+lam*np.eye(len(tr)),target-prior@Y[tr].T)
                        pred[j]=(prior+delta@Y[tr])/root
                    err=pred[good]-A[good]
                    records.append((float(np.mean(err**2@evalw)),name,power,bandwidth,ridge,init,
                                    float(np.mean(err[:,[0,48]]**2)),float(np.mean(err[:,[1,2,3,49,50,51]]**2))))
records.sort()
print("Best Gram completions: score,feature,power,temporal bandwidth,ridge,initialGram,DCerror,shapeerror")
for r in records[:20]:print(r)
json.dump(records,open("/work/gram_cv.json","w"))

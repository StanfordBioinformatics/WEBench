# WHY: Examine held-out weight errors and test bias-update relations derived from incoming/outgoing weight changes.
import numpy as np,pickle,itertools
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for band in ["mean","temporal","bias"]:
    score,idx=results[band][0];spec,pred,err=models[idx];cols=bands[band]
    print("\nBEST",band,spec)
    print("actual",Y[good][:,cols])
    print("LOO predicted",Y[good][:,cols]-err[:,cols])
    # Distinct model families among the top results.
    seen=set()
    for sc,ii in results[band]:
        sp,pr,er=models[ii]
        if sp[0] not in seen:
            seen.add(sp[0])
            print("family",sp,"MSE",sc,"bad mean/bias",pr[:,[0,48,96]]/np.array([np.sqrt(48),np.sqrt(48),1]))
        if len(seen)==6:break
B=S["W2"];B0=I["W2"];db=S["b2"]-I["b2"];db1=S["b1"]-I["b1"]
P={}
for name,X in [("B0",B0),("B",B),("mid",.5*(B+B0)),("dB",B-B0)]:
    for vn,v in [("db2",db),("b2",S["b2"]),("b20",I["b2"]),("sign_db2",np.sign(db))]:
        P[name+"_"+vn]=X.T@v
print("\nbias directional predictor correlations")
for n,x in P.items():print(n,np.corrcoef(x[good],db1[good])[0,1],x[bad])
ans=[]
names=list(P)
for k in [1,2,3]:
    for ns in itertools.combinations(names,k):
        X=np.stack([P[n] for n in ns],1)
        X=X/np.maximum(X.std(0),1e-10)
        for intercept in [False,True]:
            XX=np.c_[np.ones(12),X] if intercept else X
            for lam in [0.01,0.1,1,3]:
                E=[]
                for j in good:
                    tr=good[good!=j]
                    coef=np.linalg.solve(XX[tr].T@XX[tr]+lam*np.eye(XX.shape[1]),XX[tr].T@db1[tr])
                    E.append(XX[j]@coef-db1[j])
                coef=np.linalg.solve(XX[good].T@XX[good]+lam*np.eye(XX.shape[1]),XX[good].T@db1[good])
                ans.append((np.mean(np.square(E)),ns,intercept,lam,I["b1"][bad]+XX[bad]@coef))
ans.sort(key=lambda a:a[0])
print("\nbest bias directional models")
for z in ans[:10]:print(z)

# WHY: Optimize tensor-only reconstruction residuals with shared initialization gains; all targets are intact weights.
import numpy as np,pickle
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
bs={"HR1_3":list(range(1,4)),"ST1_2":[49,50],
    "HR4_10":list(range(4,11)),"ST3_10":list(range(51,59)),
    "HR11_47":list(range(11,48)),"ST11_47":list(range(59,96)),
    "temporal":list(range(1,8))+list(range(49,56))}
names=["B","dB","Bgramdiffpos","CB","dCB","DCB","DCdB","CdB","dB_dbproj","B_bproj",
       "backcTrue_0.5","backcFalse_1","backdiffFalse_0.25"]
out={b:[] for b in bs}
for name in names:
    for norm in [False,True]:
        X=features[name].copy()
        if norm:X/=np.maximum(np.linalg.norm(X,axis=0),1e-10)
        G=X.T@X;G/=np.trace(G)/12
        ev,U=np.linalg.eigh(G)
        for rank in [0,1,2,4,6]:
            K=G if rank==0 else (U[:,-rank:]*ev[-rank:])@U[:,-rank:].T
            for inter in [0,1]:
                KK=K+inter
                for lam in [.001,.01,.1,.3,1,3,10,100]:
                    Q=np.linalg.inv(KK[np.ix_(good,good)]+lam*np.eye(9))
                    H=Q/np.diag(Q)[:,None]
                    L=KK[np.ix_(bad,good)]@Q
                    for band,cols in bs.items():
                        cols=np.array(cols)
                        crosscols=(cols+48)%96
                        target=H@Y[good][:,cols]
                        e0=H@Y0[good][:,cols]
                        ec=H@Y0[good][:,crosscols]
                        for cross in [False,True]:
                            E=np.stack([e0.ravel(),ec.ravel()],1) if cross else e0.ravel()[:,None]
                            coef=np.linalg.lstsq(E,target.ravel(),rcond=None)[0]
                            coef[0]=np.clip(coef[0],0,5)
                            if cross:coef[1]=np.clip(coef[1],-2,2)
                            err=target-coef[0]*e0-(coef[1]*ec if cross else 0)
                            prior=coef[0]*Y0[:,cols]+(coef[1]*Y0[:,crosscols] if cross else 0)
                            pred=prior[bad]+L@(Y[:,cols]-prior)[good]
                            spec=(name,norm,rank,inter,lam,cross,coef)
                            out[band].append((np.mean(err**2),spec,pred,err))
for band,v in out.items():
    v.sort(key=lambda z:z[0])
    print("\nBAND",band,"baseline initial MSE",np.mean((Y[good][:,bs[band]]-Y0[good][:,bs[band]])**2))
    seen=set()
    for score,spec,pred,err in v:
        if spec[0] in seen:continue
        seen.add(spec[0])
        print("MSE",round(score,6),"spec",spec,"pred",np.round(pred,4) if len(bs[band])<=3 else "norm "+str(np.round(np.linalg.norm(pred,axis=1),4)))
        if len(seen)==4:break
with open("/work/gain_kernel_models.pkl","wb") as f:pickle.dump((out,bs),f)

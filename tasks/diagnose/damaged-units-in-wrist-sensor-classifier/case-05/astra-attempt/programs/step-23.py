# WHY: Compare downstream-importance-weighted tensor geometries, using intact weights as the only reconstruction targets.
import numpy as np,pickle
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
B=S["W2"];B0=I["W2"];C=S["W3"];C0=I["W3"];D=S["W4"];D0=I["W4"]
weights={
"Cnorm":np.linalg.norm(C,axis=0),
"dCnorm":np.linalg.norm(C-C0,axis=0),
"DCnorm":np.linalg.norm(D@C,axis=0),
"Cpath":np.sqrt(np.sum((D*D)@(C*C),axis=0))}
new={}
for n,w in weights.items():
    w=w/np.mean(w)
    for power in [.5,1,2]:
        sc=np.maximum(w,1e-5)**power
        new[f"{n}{power}_B"]=sc[:,None]*B
        new[f"{n}{power}_dB"]=sc[:,None]*(B-B0)
        T=D@C@(sc[:,None]*B)
        new[f"{n}{power}_DCB"]=T
        Gb=B.T@(sc[:,None]**2*B)-B0.T@(sc[:,None]**2*B0)
        ev,U=np.linalg.eigh(Gb)
        new[f"{n}{power}_bal"]=np.diag(np.sqrt(np.maximum(ev,0)))@U.T
for power in [.5,1,2]:
    sc=np.linalg.norm(D,axis=0);sc=(sc/sc.mean())**power
    new[f"Dnorm{power}_DCB"]=(D*sc)@C@B
    new[f"Dnorm{power}_DCdB"]=(D*sc)@C@(B-B0)
bs={"mean":[0,48],"bias":[96],"HR1_3":[1,2,3],"ST1_2":[49,50]}
out={b:[] for b in bs}
for name,X0 in new.items():
    for norm in [False,True]:
        X=X0.copy()
        if norm:X/=np.maximum(np.linalg.norm(X,axis=0),1e-10)
        G=X.T@X;G/=np.trace(G)/12
        ev,U=np.linalg.eigh(G)
        for rank in [0,1,2,3,4,6]:
            K=G if rank==0 else (U[:,-rank:]*ev[-rank:])@U[:,-rank:].T
            for inter in [0,1]:
                KK=K+inter
                for lam in [.001,.01,.1,.3,1,3,10]:
                    Q=np.linalg.inv(KK[np.ix_(good,good)]+lam*np.eye(9))
                    H=Q/np.diag(Q)[:,None];L=KK[np.ix_(bad,good)]@Q
                    for band,cols in bs.items():
                        cols=np.array(cols);T=H@Y[good][:,cols];E=H@Y0[good][:,cols]
                        if band in ["mean","bias"]:
                            gains=[(a,0.) for a in [0,1]]
                        else:
                            Ec=H@Y0[good][:,(cols+48)%96]
                            co=np.linalg.lstsq(np.c_[E.ravel(),Ec.ravel()],T.ravel(),rcond=None)[0]
                            gains=[(np.clip(co[0],0,8),np.clip(co[1],-3,3))]
                        for a,c in gains:
                            prior=a*Y0[:,cols]
                            if c:prior=prior+c*Y0[:,(cols+48)%96]
                            er=H@(Y[:,cols]-prior)[good]
                            pred=prior[bad]+L@(Y[:,cols]-prior)[good]
                            spec=(name,norm,rank,inter,lam,a,c)
                            out[band].append((np.mean(er**2),spec,pred,er))
for band,v in out.items():
    v.sort(key=lambda z:z[0])
    print("\nBAND",band);seen=set()
    for mse,spec,pred,er in v:
        if spec[0] in seen:continue
        seen.add(spec[0]); print(round(mse,7),spec,"pred",np.round(pred/(np.sqrt(48) if band=="mean" else 1),4))
        if len(seen)==5:break
with open("/work/weighted_models.pkl","wb") as f:pickle.dump((out,bs,new),f)

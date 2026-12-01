# WHY: Cross-validate weight-only kernel reconstructions of intact bottleneck rows, including temporal frequency bands.
import numpy as np
from scipy.fft import dct
S=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
B=S["W2"]; C=S["W3"]; D=S["W4"]; B0=I["W2"]; C0=I["W3"]; D0=I["W4"]
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
F=dct(S["W1"].reshape(12,2,48),norm="ortho",axis=2).reshape(12,96)
F0=dct(I["W1"].reshape(12,2,48),norm="ortho",axis=2).reshape(12,96)
Y=np.c_[F,S["b1"]];Y0=np.c_[F0,I["b1"]]
p=lambda a:np.maximum(a,0)
features={"B":B,"dB":B-B0,"CB":C@B,"DCB":D@C@B,
          "dCB":(C-C0)@B,"CdB":C@(B-B0),"DCdB":D@C@(B-B0),
          "DpCB":D@p(C)@B, "DabsCB":D@np.abs(C)@B,
          "pDCB":p(D)@C@B,"pDpCB":p(D)@p(C)@B,
          "Bp":p(B), "Bn":p(-B)}
for dc in [False,True]:
    dd=D-D.mean(0) if dc else D
    for q in [0,0.25,0.5,0.75,1]:
        Z3=p(dd) if q==0 else dd if q==1 else p(dd)+q*np.minimum(dd,0)
        Z2=Z3@C
        features[f"back{dc}_{q}"]=p(Z2)@B
        features[f"backdiff{dc}_{q}"]=p(Z2)@(B-B0)
        features[f"backc{dc}_{q}"]=(p(Z2)-p(Z2).mean(0))@B
# Bias-directed removal from weight updates.
v=S["b2"]-I["b2"]
features["dB_dbproj"]=(B-B0)-np.outer(v,v@(B-B0))/(v@v)
v=S["b2"]
features["B_bproj"]=B-np.outer(v,v@B)/(v@v)
gramdiff=B.T@B-B0.T@B0
ev,U=np.linalg.eigh(gramdiff)
features["Bgramdiffpos"]=np.diag(np.sqrt(np.maximum(ev,0)))@U.T
bands={"mean":[0,48],"low":list(range(4))+list(range(48,52)),
       "temporal":list(range(1,8))+list(range(49,56)),
       "high":list(range(8,48))+list(range(56,96)),"bias":[96],"all":list(range(97))}
models=[]; results={k:[] for k in bands}
for name,X in features.items():
    for norm in [False,True]:
        if norm:X=X/np.maximum(np.linalg.norm(X,axis=0),1e-10)
        G=X.T@X
        G/=np.trace(G)/12
        for rank in [0,1,2,3,4,6]:
            ev,U=np.linalg.eigh(G)
            K=G if rank==0 else (U[:,-rank:]*ev[-rank:])@U[:,-rank:].T
            for intercept in [0,1]:
                KK=K+intercept
                for lam in [0.001,0.01,0.1,0.3,1,3,10]:
                    Q=np.linalg.inv(KK[np.ix_(good,good)]+lam*np.eye(9))
                    # LOO kernel ridge formula, entirely on weight tensors.
                    for initfactor in [0,1]:
                        T=Y-initfactor*Y0
                        alpha=Q@T[good]
                        err=alpha/np.diag(Q)[:,None]
                        pred=initfactor*Y0[bad]+KK[np.ix_(bad,good)]@alpha
                        spec=(name,norm,rank,intercept,lam,initfactor)
                        idx=len(models);models.append((spec,pred,err))
                        for band,cols in bands.items():
                            score=np.mean(err[:,cols]**2)
                            results[band].append((score,idx))
for band,lst in results.items():
    lst.sort()
    print("\nBAND",band,"baseline MSE",np.mean((Y[good][:,bands[band]]-Y[good][:,bands[band]].mean(0))**2))
    for score,idx in lst[:5]:
        spec,pred,err=models[idx]
        print("mse",round(score,6),spec,"pred HR/step/bias",np.round(pred[:,[0,48,96]]/np.array([np.sqrt(48),np.sqrt(48),1]),4))
import pickle
with open("/work/kernel_reconstruction.pkl","wb") as f:
    pickle.dump((models,results,bands,features,Y,Y0),f)

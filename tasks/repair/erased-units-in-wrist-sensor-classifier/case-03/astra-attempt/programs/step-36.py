# WHY: Test a local weight-update reciprocity model using only initial/final tensors and weight-space neighborhoods.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");jv=np.load("/work/joint_anchor_validation.npz")
sv=np.load("/work/smoothing_validation.npz")
A=z["W1"];A0=ini["W1"];a=z["b1"];a0=ini["b1"];B=z["W2"];B0=ini["W2"]
good=mv["good"];lost=z["lost_units"].astype(int);active=np.sort(np.r_[good,lost])
P=np.eye(320)-mv["QA"]@mv["QA"].T
F0=np.c_[A0,a0];F=np.c_[A,a];FD=F-F0
S0=np.c_[A0[:,:48].sum(1),A0[:,48:].sum(1),a0]
S=np.c_[A[:,:48].sum(1),A[:,48:].sum(1),a]
Binit=B0[active]
features={"initial_summary":S0,"final_summary":S,"combined":np.c_[S0,S],
          "initial_full":F0,"final_full":F}
targets=(B[good]-jv["pred"])@P
records=[];allpred={}
for name,feat in features.items():
    feat=feat-feat.mean(0);feat/=np.maximum(feat.std(0),.02)
    G=feat@feat.T/feat.shape[1]
    dist=np.maximum(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,0)
    for length in [.2,.7,2,10]:
        KK=np.exp(-dist/(length*np.median(dist)))
        np.fill_diagonal(KK,0)
        KK/=np.maximum(KK.sum(1,keepdims=True),1e-20)
        grams=np.einsum("ik,ak,bk->iab",KK,Binit,Binit,optimize=True)
        for ridge in [.0003,.001,.003]:
            gram=grams+ridge*np.eye(len(active))[None,:,:]
            for anchor,AA in [("initial",F0),("mid",(F0+F)/2),("final",F)]:
                V=FD@AA.T
                rhs=np.einsum("ak,ik,ki->ia",Binit,KK,V,optimize=True)
                pred=np.linalg.solve(gram,rhs[:,:,None])[:,:,0].T
                full=np.zeros_like(B);full[active]=pred
                full=full@P
                # Cross-fit a single global coefficient against coefficient residuals.
                cvcoef=[]
                for jj,j in enumerate(good):
                    mask=good!=j
                    x=full[good[mask]].ravel();y=targets[mask].ravel()
                    beta=x@y/(x@x+1e-30)
                    cvcoef.append(beta)
                corr=np.mean([np.corrcoef(full[j],targets[k])[0,1] for k,j in enumerate(good)])
                cv=jv["pred"]+np.array(cvcoef)[:,None]*full[good]
                err=cv-B[good]
                mse=np.sum(err*err)/np.sum(B[good]**2)
                rec=(mse,corr,name,length,ridge,anchor)
                records.append(rec);allpred[rec[2:]]=full
print("best reciprocity corrections",sorted(records)[:15])
print("baseline relative error",np.sum((jv["pred"]-B[good])**2)/np.sum(B[good]**2))
best=min(records)
np.savez("/work/reciprocity_validation.npz",basis=allpred[best[2:]],config=np.array(best[2:],dtype=str),good=good)

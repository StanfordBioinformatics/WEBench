# WHY: Reconstruct weight-space projections from their recovered initialization values, validating against held-out weight coefficients.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");iv=np.load("/work/init_aware_validation.npz")
sv=np.load("/work/smoothing_validation.npz")
B=z["W2"];B0=ini["W2"];A=z["W1"];good=mv["good"];lost=z["lost_units"].astype(int)
Q0=mv["QA"];basecv=iv["pred"];basefinal=iv["final"];K=sv["K"]
D=np.c_[dct(A[:,:48],norm="ortho",axis=1),dct(A[:,48:],norm="ortho",axis=1)]
def forecast(Q,lam,clip):
    X=B0@Q;Y=B@Q
    cv=np.zeros((len(good),Q.shape[1]));final=np.zeros((len(lost),Q.shape[1]))
    for it,j in enumerate(list(good)+[-1]):
        tr=good[good!=j] if j>=0 else good;te=np.array([j]) if j>=0 else lost
        mx=X[tr].mean(0);my=Y[tr].mean(0)
        xx=X[tr]-mx;yy=Y[tr]-my
        slope=(np.sum(xx*yy,axis=0)+lam*2)/(np.sum(xx*xx,axis=0)+lam)
        if clip:slope=np.clip(slope,0,12)
        pp=(X[te]-mx)*slope+my
        if j>=0:cv[it]=pp[0]
        else:final=pp
    return cv,final
records=[];saved={}
for freq in [0,2,4,8,16,24,47]:
    F=np.c_[Q0,D[:,1:freq+1],D[:,49:49+freq]]
    Q,_=np.linalg.qr(F)
    for lam in [.0003,.001,.003,.01,.03]:
        pc,pf=forecast(Q,lam,True)
        for mainblend in [.25,.5,.75,1]:
            for extra in ([0] if freq==0 else [.25,.5,.75,1]):
                weights=np.r_[0,np.full(7,mainblend),np.full(Q.shape[1]-8,extra)]
                cv=basecv+((pc-basecv@Q)*weights)@Q.T
                final=basefinal+((pf-basefinal@Q)*weights)@Q.T
                err=cv-B[good]
                mse=np.sum(err**2)/np.sum(B[good]**2)
                kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
                rec=(mse,kmse,freq,lam,mainblend,extra)
                records.append(rec);saved[rec[2:]]=(cv,final)
print("best projection-gain repairs",sorted(records)[:20])
print("best kernel-weighted",sorted(records,key=lambda r:r[1])[:8])
best=min(records);cv,final=saved[best[2:]]
bias=np.load("/work/provisional.npz")["b2_rows"]
np.savez("/work/projection_repair.npz",W2_rows=final,b2_rows=bias)
np.savez("/work/answer.npz",W2_rows=np.asarray(final,dtype=np.float64),b2_rows=np.asarray(bias,dtype=np.float64))
np.savez("/work/projection_validation.npz",pred=cv,final=final,good=good,config=np.array(best[2:]))
print("selected",best)
print("row correlations",np.round([np.corrcoef(cv[k],B[j])[0,1] for k,j in enumerate(good)],3))
print("candidate norms",np.linalg.norm(final,axis=1))

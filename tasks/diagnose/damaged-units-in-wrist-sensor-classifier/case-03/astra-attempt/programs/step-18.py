# WHY: Cross-validate weight-to-weight reconstruction models using only intact parameter rows.
import numpy as np
from scipy.fft import dct
D=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
good=np.setdiff1d(np.arange(12),[0,2,9]); bad=np.array([0,2,9])
A=np.c_[dct(D["W1"].reshape(12,2,48),axis=-1,norm="ortho").reshape(12,96),D["b1"]]
A0=np.c_[dct(I["W1"].reshape(12,2,48),axis=-1,norm="ortho").reshape(12,96),I["b1"]]
B=D["W2"]; C=D["W3"]; E=D["W4"]; B0=I["W2"]; C0=I["W3"]; E0=I["W4"]
print("Init->final DCT correlations by modality, first10")
for m in range(2):
    print(m,[round(np.corrcoef(A[good,m*48+k],A0[good,m*48+k])[0,1],3) for k in range(10)])
raw={
"B":B, "dB":B-B0, "CB":C@B, "dCB":(C-C0)@B,
"CdB":C@(B-B0), "dCdB":(C-C0)@(B-B0),
"ECB":(E-E.mean(0))@C@B,
"EdCB":(E-E.mean(0))@(C-C0)@B,
"ECdB":(E-E.mean(0))@C@(B-B0),
}
groups={"DC":[0,48],"low":[*range(6),*range(48,54)],
        "mid":[*range(6,16),*range(54,64)],"high":[*range(16,48),*range(64,96)],"bias":[96]}
# Two analytic temporal metrics, not data-derived.
w=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
records=[]
for name,F in raw.items():
    H=F.T@F
    for norm in [False,True]:
        G=H.copy()
        if norm: G=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
        ev,U=np.linalg.eigh(G)
        for power in [.25,.5,1,2]:
            K=(U*np.maximum(ev,1e-12)**power)@U.T
            K/=np.mean(np.diag(K))
            for lam in [.001,.01,.03,.1,.3,1,3,10]:
                P=np.zeros((12,12))
                for j in good:
                    ix=good[good!=j]
                    P[j,ix]=np.linalg.solve(K[np.ix_(ix,ix)]+lam*np.eye(len(ix)),K[ix,j])
                for alpha in [0,.5,1,1.5]:
                    pred=alpha*A0+P@(A-alpha*A0)
                    err=pred[good]-A[good]
                    score=float(np.mean(err**2@w))
                    stats=[float(np.mean(err[:,ix]**2)) for ix in groups.values()]
                    records.append((score,name,norm,power,lam,alpha,*stats))
records.sort()
print("Best overall smooth-weight errors: score,name,normalize,power,lambda,initfactor, DC,low,mid,high,bias")
for r in records[:20]:print(r)
for gi,gn in enumerate(groups):
    print("Best for",gn,sorted(records,key=lambda r:r[6+gi])[:3])
print("Initial-only group errors",[(gn,float(np.mean((A0[good][:,ix]-A[good][:,ix])**2))) for gn,ix in groups.items()])
np.savez("/work/reconstruction_data.npz",A=A,A0=A0,good=good,bad=bad,**{"F_"+k:v for k,v in raw.items()})
import json
json.dump(records,open("/work/kernel_cv.json","w"))

# WHY: Measure reconstruction of known weights by spatial frequency, using only supplied weight tensors.
import numpy as np,itertools
from scipy.fft import dctn
from scipy.optimize import nnls
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
bad=np.array([3,7,11]); good=np.array([i for i in range(12) if i not in bad])
norms=np.linalg.norm(A,axis=1)
X=A/norms[:,None]
F=dctn(X.reshape(12,28,28),axes=(1,2),norm="ortho").reshape(12,-1)
freq=np.sqrt(np.add.outer(np.arange(28)**2,np.arange(28)**2)).ravel()
bands=[(0,1),(1,3),(3,6),(6,12),(12,20),(20,40)]
def gram(Y):
    K=Y@Y.T
    return K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
C=((V-V.mean(axis=0))@B).T
Ks={str(q):gram((np.sign(B)*abs(B)**q).T) for q in [0,.5,1,2]}
Ks["C"]=gram(C)
records=[]
for lo,hi in bands:
    ix=np.flatnonzero((freq>=lo)&(freq<hi)); Y=F[:,ix]
    best=[]
    for kname,lam,mu in itertools.product(Ks,[0,.1,.3,1,3,10],[0,-.03,.03,.1,.3]):
        H=Ks[kname]+mu
        preds=[]; means=[]
        for j in good:
            g=good[good!=j]
            co=np.linalg.solve(H[np.ix_(g,g)]+lam*np.eye(len(g)),H[g,j])
            preds.append(co@Y[g]); means.append(Y[g].mean(axis=0))
        P=np.array(preds); M=np.array(means); target=Y[good]
        design=np.stack([P,M],axis=0).reshape(2,-1).T
        # Mild scalar-calibration regularization discourages extreme band-specific coefficients.
        scale=np.sum(target**2)
        beta=nnls(np.vstack([design,np.sqrt(.01*scale)*np.eye(2)]),
                  np.r_[target.ravel(),0.,0.])[0]
        pred=beta[0]*P+beta[1]*M
        error=np.sum((pred-target)**2)/scale
        best.append((float(error),kname,lam,mu,beta.tolist()))
    win=sorted(best,key=lambda z:z[0])[:5]
    energy=float(np.sum(Y[good]**2)/len(good))
    print("band",lo,hi,"coordinates",len(ix),"native mean energy",energy,"best",win)
    records.append({"band":[lo,hi],"energy":energy,"best":win})
import json
with open("/work/frequency_cv.json","w") as f: json.dump(records,f)
print("native row means",A[good].mean(axis=1))

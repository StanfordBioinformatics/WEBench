# WHY: Compare learned weight-update geometries and cross-validate tensor-to-tensor reconstruction on intact units.
import numpy as np
from scipy.fft import dct
S=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
A=S["W1"]; A0=I["W1"]; B=S["W2"]; B0=I["W2"]; C=S["W3"]; C0=I["W3"]; D=S["W4"]; D0=I["W4"]
good=np.array([0,2,4,5,6,7,8,10,11]); bad=np.array([1,3,9])
dA=A-A0;dB=B-B0
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def cos(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print("delta B cosine\n",cos(dB.T))
print("delta A cosine\n",cos(dA))
Gs={
"B":B.T@B,"dB":dB.T@dB,"Bgramdiff":B.T@B-B0.T@B0,
"CB":(C@B).T@(C@B),"dCB":((C-C0)@B).T@((C-C0)@B),
"CdB":(C@dB).T@(C@dB),"DCB":(D@C@B).T@(D@C@B),
"DdCdB":((D-D0)@(C-C0)@dB).T@((D-D0)@(C-C0)@dB)}
F=dct(dA.reshape(12,2,48),axis=2,norm="ortho")
ij=np.triu_indices(len(good),1)
for K in [1,2,4,8,48]:
    T=F[:,:,:K].reshape(12,-1);G=T@T.T
    print("DCT update K",K)
    for name,H in Gs.items():
        print(name,round(np.corrcoef(G[np.ix_(good,good)][ij],H[np.ix_(good,good)][ij])[0,1],3),end="; ")
    print()
# Report raw feature means, which are coefficients of weight-derived constant directions, not network evaluations.
print("healthy final HR / step / bias")
print(np.c_[A[good,:48].mean(1),A[good,48:].mean(1),S["b1"][good]])
print("healthy update HR / step / bias")
print(np.c_[dA[good,:48].mean(1),dA[good,48:].mean(1),(S["b1"]-I["b1"])[good]])
np.savez("/work/weight_grams.npz",**Gs)

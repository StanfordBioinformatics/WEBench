# WHY: Diagnose faults from recovered initialization and measure weight-only relations usable for reconstruction.
import numpy as np
from scipy.fft import dct
D=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
bad=np.array([0,2,9]); good=np.setdiff1d(np.arange(12),bad)
A=np.c_[D["W1"],D["b1"]]; A0=np.c_[I["W1"],I["b1"]]
B=D["W2"]; B0=I["W2"]; dB=B-B0
C=D["W3"]; C0=I["W3"]; E=D["W4"]; E0=I["W4"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
f=dct(D["W1"].reshape(12,2,48),axis=-1,norm="ortho")
f0=dct(I["W1"].reshape(12,2,48),axis=-1,norm="ortho")
print("High-frequency init correlations",[(j,round(np.corrcoef(f[j,:,12:].ravel(),f0[j,:,12:].ravel())[0,1],3)) for j in range(12)])
print("Original initial means/bias\n",np.c_[I["W1"][:,:48].sum(1),I["W1"][:,48:].sum(1),I["b1"]])
Mats={
 "B":B.T@B,"dB":dB.T@dB,"Bdiff":B.T@B-B0.T@B0,
 "B0TdB":B0.T@dB,"BmidTdB":((B+B0)/2).T@dB,
 "CB":(C@B).T@(C@B),"EdCB":(E@(C-C0)@B).T@(E@(C-C0)@B),
 "PCB":(E@C@B).T@(E@C@B)
}
targets={"A":A@A.T,"dA":(A-A0)@(A-A0).T,
         "Adiff":A@A.T-A0@A0.T,"A0TdA":A0@(A-A0).T}
ix=np.ix_(good,good); mask=~np.eye(len(good),dtype=bool)
for name,g in targets.items():
    print(name,[(k,round(np.corrcoef(g[ix][mask],h[ix][mask])[0,1],3)) for k,h in Mats.items()])
print("dB bias coupling",np.c_[B0.T@(D["b2"]-I["b2"]),B.T@(D["b2"]-I["b2"]),dB.T@(D["b2"]-I["b2"]),A[:,-1]-A0[:,-1]])
np.save("/work/faults.npy",bad)

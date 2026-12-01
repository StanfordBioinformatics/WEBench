# WHY: Recover initialization tensors and identify overwritten rows from their weight-only initialization fingerprints.
import numpy as np
from scipy.fft import dct
S=np.load("/work/source.npz"); seed=int(np.load("/work/source_seed.npy"))
r=np.random.RandomState(seed).randint(0,2**32,size=80564,dtype=np.uint32)
u=(r&0xffffff).astype(np.float64)/2**24
I={};offset=0
for name in S.files:
    shape=S[name].shape;n=S[name].size
    fan={"W1":96,"b1":96,"W2":12,"b2":12,"W3":256,"b3":256,"W4":256,"b4":256}[name]
    bound=np.float32(1/np.sqrt(fan))
    I[name]=((u[offset:offset+n]*float(2*bound)-float(bound)).astype(np.float32).astype(float)).reshape(shape)
    offset+=n
print("generated parameters",offset)
print("W3 known-column max error",np.max(np.abs(I["W3"][:,[46,138]]-S["W3"][:,[46,138]])))
print("W2 dead-row max error",np.max(np.abs(I["W2"][[46,138]]-S["W2"][[46,138]])))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=S["W1"]; A0=I["W1"]
F=dct(A.reshape(12,2,48),axis=2,norm="ortho")
F0=dct(A0.reshape(12,2,48),axis=2,norm="ortho")
print("initial b1",I["b1"])
print("b1 delta",S["b1"]-I["b1"])
print("row initialization cosine",np.sum(A*A0,1)/np.linalg.norm(A,axis=1)/np.linalg.norm(A0,axis=1))
for k in [0,8,16,24,32]:
    X=F[:,:,k:]; Y=F0[:,:,k:]
    print("DCT >= ",k,"cos",np.sum(X*Y,axis=(1,2))/np.linalg.norm(X,axis=(1,2))/np.linalg.norm(Y,axis=(1,2)),
          "residual norm",np.linalg.norm(X-Y,axis=(1,2)))
dA=A-A0; dB=S["W2"]-I["W2"]
print("incoming delta norms",np.linalg.norm(dA,axis=1))
print("outgoing delta norms",np.linalg.norm(dB,axis=0))
print("delta HR means",dA[:,:48].mean(1))
print("delta step means",dA[:,48:].mean(1))
np.savez("/work/initial.npz",**I)

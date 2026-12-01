# WHY: Search for an initialization seed using residual correlations with weight tensors, not network behavior.
import numpy as np, time
from scipy.fft import dct
S=np.load("/work/source.npz"); A=S["W1"]; B=S["W2"]; b2=S["b2"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for name in S.files:
    a=S[name]
    print(name, "range",a.min(),a.max(),"mean",a.mean(),"std",a.std(),
          "float32 exact",np.mean(a==a.astype(np.float32).astype(np.float64)))
print("W2 bias least squares direction", np.linalg.lstsq(B,-b2,rcond=None)[0])
print("W2 column means", B.mean(0))
F=dct(A.reshape(12,2,48),axis=2,norm="ortho")
print("W1 high-frequency norms",np.linalg.norm(F[:,:,16:],axis=(1,2)))
target=B.ravel()[:1024]; target=target-target.mean()
target/=np.linalg.norm(target)
scores=[]
t=time.time()
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=1164+1024,dtype=np.uint32)
    z=(r[1164:]&np.uint32(0xffffff)).astype(np.float64)/2**24-.5
    score=z@target/np.linalg.norm(z)
    scores.append((score,seed))
scores.sort(reverse=True)
print("seed search seconds",time.time()-t)
print("top seed matches",scores[:12])
np.save("/work/seed_scores.npy",np.asarray(scores))

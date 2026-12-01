# WHY: Analyze only matrix products and spectra; these determine algebraic compression metrics.
import numpy as np
w=np.load("/work/source_weights.npz")
w1,w2,w3=w["W1"],w["W2"],w["W3"]
q=(np.eye(10)-np.ones((10,10))/10)@w3
for name,m in [("W2 W1",w2@w1),("Q W2 W1",q@w2@w1)]:
    s=np.linalg.svd(m,compute_uv=False)
    print(name, "spectrum",s[:20], "rank8 energy",sum(s[:8]**2)/sum(s**2))
print("W1 row squared norms quantiles",np.quantile(np.sum(w1*w1,axis=1),[0,.1,.5,.9,1]))
print("W2 row squared norms quantiles",np.quantile(np.sum(w2*w2,axis=1),[0,.1,.5,.9,1]))
print("Q column squared norms quantiles",np.quantile(np.sum(q*q,axis=0),[0,.1,.5,.9,1]))
print("W1 column energy, averaged by image row")
print(np.mean(np.sum(w1*w1,axis=0).reshape(28,28),axis=1))
print("W2 affine constant quantiles",
      np.quantile(w2@(1+w["b1"])+w["b2"],[0,.1,.5,.9,1]))
# Spatially smooth matrix metric: a deterministic image-grid operator, not images.
from scipy.fft import dct
d=dct(np.eye(28),type=2,norm="ortho",axis=0)
u=np.kron(d.T,d.T)
freq=(np.arange(28)[:,None]**2+np.arange(28)[None,:]**2).ravel()
for power in [0,1,2]:
    lam=(1+freq/4)**(-power)
    lam*=784/lam.sum()
    r=w1@(u*np.sqrt(lam))
    s=np.linalg.svd(q@w2@r,compute_uv=False)
    print("smoothness",power,"output product singular values",s)
np.savez("/work/weight_metrics.npz",Q=q,DCT=u,freq=freq)

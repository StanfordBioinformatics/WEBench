# WHY: Validate the RNG convention and search correlations with conv2 weights, not network behavior.
import numpy as np
try:
    import torch
    gen = torch.Generator().manual_seed(42)
    actual = torch.rand(8, generator=gen).numpy()
    r = np.random.RandomState(42).randint(0,2**32,8,dtype=np.uint32)
    predicted = (r & np.uint32(0xffffff)).astype(float)/2**24
    print("PyTorch uniform convention agrees:", np.max(np.abs(actual-predicted)))
except ImportError:
    print("PyTorch unavailable; testing the standard low-24-bit MT19937 convention.")

w = np.asarray(W["conv2_w"])
t = w - w.mean(axis=(2,3),keepdims=True)
t /= np.linalg.norm(t.reshape(64,-1),axis=1)[:,None,None,None]
t = t.ravel()[:3840]
t /= np.linalg.norm(t)
offsets = [1440,1472,1568,1600,1696,1728]
best=[]
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,5568,dtype=np.uint32)
    u=(r & np.uint32(0xffffff)).astype(float)/2**24-.5
    vals=[(float(t @ u[o:o+3840])*np.sqrt(12),o) for o in offsets]
    score,off=max(vals)
    if len(best)<15 or score>best[-1][0]:
        best.append((score,seed,off))
        best.sort(reverse=True)
        best=best[:15]
print("Top conv2 standardized correlations:",best)
np.save("/work/conv2_seed_top.npy",np.asarray(best))

# Independent held-out weight coefficients test the proposed seeds.
full=w-w.mean(axis=(2,3),keepdims=True)
full/=np.linalg.norm(full.reshape(64,-1),axis=1)[:,None,None,None]
tail=full.ravel()[3840:]
tail/=np.linalg.norm(tail)
for _,seed,off in best:
    r=np.random.RandomState(seed).randint(0,2**32,off+30720,dtype=np.uint32)
    u=(r & np.uint32(0xffffff)).astype(float)/2**24-.5
    z=float(tail @ u[off+3840:off+30720])*np.sqrt(12)
    print("Validation",seed,off,round(z,3))
for i in range(1,7):
    a=np.asarray(W[f"conv{i}_w"]).reshape(len(W[f"conv{i}_b"]),-1)
    a=(a-a.mean(1,keepdims=True))/a.std(1,keepdims=True)
    print("conv",i,"normalized excess kurtosis",float(np.mean(a**4)-3))

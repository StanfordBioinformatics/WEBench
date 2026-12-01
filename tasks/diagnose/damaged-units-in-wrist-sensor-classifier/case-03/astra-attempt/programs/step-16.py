# WHY: Reconstruct initial weights from the verified seed and measure incoming-row initialization consistency.
import numpy as np
from scipy.fft import dct
D=np.load("/work/source.npz")
rng=np.random.RandomState(310965649)
init={}; variants=[{}, {}, {}]
for name in D.files:
    a=D[name]; shape=a.shape
    fan={"W1":96,"b1":96,"W2":12,"b2":12,"W3":256,"b3":256,"W4":256,"b4":256}[name]
    u=(rng.randint(0,2**32,size=a.size,dtype=np.uint32)&np.uint32(0xffffff)).astype(np.float64).reshape(shape)/2**24
    bound=1/np.sqrt(fan); bf=np.float32(bound)
    variants[0][name]=((u*2-1)*bound).astype(np.float32).astype(np.float64)
    variants[1][name]=((u.astype(np.float32)*np.float32(2*bf))-bf).astype(np.float64)
    variants[2][name]=(u*float(np.float32(2*bf))-float(bf)).astype(np.float32).astype(np.float64)
for i,v in enumerate(variants):
    print("uniform variant",i,"W2 dead-row max error",np.max(np.abs(v["W2"][61]-D["W2"][61])),"matches",np.sum(v["W2"][61]==D["W2"][61]))
best=min(range(3),key=lambda i:np.max(np.abs(variants[i]["W2"][61]-D["W2"][61])))
I=variants[best]
np.savez("/work/initial.npz",**I)
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=D["W1"]; A0=I["W1"]; delta=A-A0
f=dct(delta.reshape(12,2,48),axis=-1,norm="ortho")
print("W1 initial cosine",[np.dot(a,z)/np.linalg.norm(a)/np.linalg.norm(z) for a,z in zip(A,A0)])
print("delta norms",np.linalg.norm(delta,axis=1))
print("delta bias",D["b1"]-I["b1"])
print("delta 8-bin means\n",delta.reshape(12,12,8).mean(2))
print("delta high-frequency RMS",np.sqrt(np.mean(f[:,:,16:]**2,axis=(1,2))))
print("delta DCT first 6 each modality\n",f[:,:,:6].reshape(12,12))
print("W2 delta column norms",np.linalg.norm(D["W2"]-I["W2"],axis=0))
print("W3 initialization cosine low-norm rows",[(int(i),float(np.corrcoef(D["W3"][i],I["W3"][i])[0,1])) for i in np.argsort(np.linalg.norm(D["W3"],axis=1))[:10]])

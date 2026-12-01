# WHY: Compute class-specific associations with conv2 inhibition and channel-scale anomalies.
import numpy as np
from scipy.stats import rankdata
W=np.load("/work/weights.npz")
paths=np.load("/work/paths.npz")
C=W["conv2_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
m=C.mean(axis=(1,2,3))
sd=C.std(axis=(1,2,3))
q=C.sum(axis=(2,3))
indicators={
    "negative_dc":-q.sum(axis=1)/(np.linalg.norm(q,axis=1)+1e-12),
    "negative_mass":-C.sum(axis=(1,2,3))/np.abs(C).sum(axis=(1,2,3)),
    "negative_dc_with_bias":-(q.sum(axis=1)+W["conv2_b"])/(np.linalg.norm(q,axis=1)+1e-12),
    "negative_bias":-W["conv2_b"]/np.linalg.norm(C.reshape(64,-1),axis=1),
    "large_scale":np.log(np.linalg.norm(C.reshape(64,-1),axis=1)),
    "spatial_dc_fraction":np.sum(q*q,axis=1)/(15*np.sum(C*C,axis=(1,2,3))),
    "negative_tail":-np.mean(np.sort(C.reshape(64,-1),axis=1)[:,:24],axis=1)/sd
}
for mode in ["signed","backpos","backcenter"]:
    d=paths[mode]
    print("\n",mode)
    for name,a in indicators.items():
        a=(a-a.mean())/(a.std()+1e-12)
        dp=np.maximum(d,0)
        dp/=dp.sum(axis=1,keepdims=True)
        v=dp@a
        print(name,np.round(v,3),"high",np.argsort(-v)[:5])
    for ch in [14,20,27,32,34,42,51]:
        print("channel",ch,"class association",np.round(d[:,ch],3))
print("\nClass similarities of signed paths")
d=paths["signed"]
print(np.round(d@d.T,2))

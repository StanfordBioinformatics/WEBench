# WHY: Compare norms of composed weight operators; no network inputs or activations are computed.
import numpy as np
z=np.load("/work/weights.npz")
ds=np.load("/work/static_directions.npz")["directions"]
w=z["conv2_w"].reshape(64,-1)
s=z["conv2_w"].sum((2,3))
wc=w-w.mean(1,keepdims=True)
wn=wc/(np.linalg.norm(wc,axis=1,keepdims=True)+1e-12)
print("Class-wise operator gain, in order 0..15:")
for gi,d in enumerate(ds):
    d=d-d.mean(1,keepdims=True)
    # Regularized class-space whitening removes shared class directions.
    eig,v=np.linalg.eigh(d@d.T)
    dw=(v*(1/np.sqrt(np.maximum(eig,eig.max()*.03))))@v.T@d
    for name,m in [("full",w),("row-normalized",wn),("spatial-sum",s)]:
        gain=np.linalg.norm(dw@m,axis=1)/(np.linalg.norm(dw,axis=1)+1e-12)
        print(gi,name,np.round(gain,3))

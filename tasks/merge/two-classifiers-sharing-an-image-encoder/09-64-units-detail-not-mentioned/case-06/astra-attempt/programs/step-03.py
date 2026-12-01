# WHY: Build an algebraically equivalent head using globally linear source units;
# create synthetic inputs solely for subsequent EXECUTE verification, not fitting.
import numpy as np
Z=np.load("/work/source_weights.npz")
fw=np.zeros((64,128),dtype=np.float64)
fb=np.zeros(64,dtype=np.float64)
vw=np.zeros((17,64),dtype=np.float64)
vb=np.zeros(17,dtype=np.float64)
cursor=0
for X,start,K in (("A",0,8),("B",8,9)):
    U=Z[X+"_fc1_w"]; b=Z[X+"_fc1_b"]
    V=Z[X+"_fc2_w"]; c=Z[X+"_fc2_b"]
    linear=(U>=0).all(axis=1)&(b>=0)
    nonlinear=np.where(~linear)[0]
    n=len(nonlinear)
    fw[cursor:cursor+n]=U[nonlinear]
    fb[cursor:cursor+n]=b[nonlinear]
    vw[start:start+K,cursor:cursor+n]=V[:,nonlinear]
    cursor+=n

    M=V[:,linear]@U[linear]
    d=c+V[:,linear]@b[linear]
    s=np.maximum(0.0,-M.min(axis=0))
    P=M+s[None,:]
    assert np.all(P>=0) and np.all(s>=0)
    # ReLU(Pg) - 1_K ReLU(sg) = Mg for every g >= 0.
    fw[cursor:cursor+K]=P
    vw[start:start+K,cursor:cursor+K]=np.eye(K)
    cursor+=K
    fw[cursor]=s
    vw[start:start+K,cursor]=-1.0
    cursor+=1
    vb[start:start+K]=d
    print(X, "nonlinear units retained:",n,
          "affine representation coefficient residual:",
          np.max(np.abs(P-s[None,:]-M)))
assert cursor==54
arrays=dict(fc1_w=fw,fc1_b=fb,fc2_w=vw,fc2_b=vb)
for name,T in arrays.items():
    assert T.dtype==np.float64 and np.isfinite(T).all() and np.abs(T).max()<=1e6
    print(name,T.shape,"max magnitude",np.abs(T).max())
np.savez("/work/answer.npz",**arrays)
print("Used units:",cursor,"zero padding:",64-cursor)

rng=np.random.default_rng(1705)
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=2.0
images[2]=rng.uniform(-2,2,(3,64,64))
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing="ij")
images[3]=np.stack((2*xx,2*yy,np.sin(4*np.pi*xx)*np.cos(3*np.pi*yy)))
coarse=rng.uniform(-2,2,(3,8,8))
images[4]=np.repeat(np.repeat(coarse,8,axis=1),8,axis=2)
np.save("/work/verification_images.npy",images)

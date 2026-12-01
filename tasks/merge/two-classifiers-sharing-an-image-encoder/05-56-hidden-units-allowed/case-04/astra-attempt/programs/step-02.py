# WHY: Construct an algebraically equivalent head on g >= 0 using only weight products.
import numpy as np
from scipy.ndimage import gaussian_filter

fw=np.zeros((56,128),dtype=np.float64)
fb=np.zeros(56,dtype=np.float64)
ow=np.zeros((14,56),dtype=np.float64)
ob=np.zeros(14,dtype=np.float64)
parts={}
cursor=0

for name,offset in (("A",0),("B",7)):
    u=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    v=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    d=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    linear=(u.min(axis=1)>=0)&(b>=0)
    nonlinear=~linear
    count=int(nonlinear.sum())
    sl=slice(cursor,cursor+count)
    fw[sl]=u[nonlinear]
    fb[sl]=b[nonlinear]
    ow[offset:offset+7,sl]=v[:,nonlinear]
    cursor+=count
    L=v[:,linear]@u[linear]
    c=d+v[:,linear]@b[linear]
    parts[name]=(offset,L,c)

for name in ("A","B"):
    offset,L,c=parts[name]
    shift=np.maximum(0.0,-L.min(axis=0))
    sl=slice(cursor,cursor+7)
    fw[sl]=L+shift
    fw[cursor+7]=shift
    ow[offset:offset+7,sl]=np.eye(7)
    ow[offset:offset+7,cursor+7]=-1.0
    ob[offset:offset+7]=c

    reconstructed=ow[offset:offset+7,cursor:cursor+8]@fw[cursor:cursor+8]
    reconstructed32=(
        ow[offset:offset+7,cursor:cursor+8].astype(np.float32).astype(np.float64)
        @fw[cursor:cursor+8].astype(np.float32).astype(np.float64)
    )
    print(name, "linear coefficient identity error:",
          np.max(np.abs(reconstructed-L)))
    print(name, "coefficient error after float32 storage:",
          np.max(np.abs(reconstructed32-L)))
    print(name, "carrier minimum:",fw[cursor:cursor+8].min(),
          "folded bias range:",c.min(),c.max())
    cursor+=8

assert cursor==51
arrays=dict(fc1_w=fw,fc1_b=fb,fc2_w=ow,fc2_b=ob)
for a in arrays.values():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**arrays)
print("Used units:",cursor,"Maximum submitted magnitude:",
      max(np.max(np.abs(a)) for a in arrays.values()))

# Synthetic inputs for an EXECUTE-only numerical sanity check, not fitting.
rng=np.random.default_rng(3703)
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=-2.0
images[2]=2.0
images[3]=rng.uniform(-2.0,2.0,(3,64,64)).astype(np.float32)
smooth=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
images[4]=(1.8*smooth/max(np.max(np.abs(smooth)),1e-12)).astype(np.float32)
np.save("/work/sanity_images.npy",images)

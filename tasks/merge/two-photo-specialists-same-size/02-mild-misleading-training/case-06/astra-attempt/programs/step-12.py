# WHY: Validate the constructed tensors and generate independent synthetic diagnostic inputs; no network is run here.
import numpy as np
from scipy.ndimage import gaussian_filter
D=np.load("/work/source_weights.npz")
A=np.load("/work/answer.npz")
expected={k[5:]:D[k].shape for k in D.files if k.startswith("base_")}
expected["fc2_w"]=(16,128); expected["fc2_b"]=(16,)
assert set(A.files)==set(expected)
for k,shape in expected.items():
    assert A[k].shape==shape and A[k].dtype==np.float64
    assert np.isfinite(A[k]).all() and np.max(np.abs(A[k]))<=1e6
for i in range(1,6):
    for suffix in ["w","b"]:
        k=f"conv{i}_{suffix}"
        assert np.array_equal(A[k],D["base_"+k])
assert np.array_equal(A["attn_q"],D["base_attn_q"])
print("Schema assertions passed; shared trunk and attention unchanged.")
rng=np.random.default_rng(58213)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
images.append(np.zeros((3,64,64)))
images.append(np.stack([xx,yy,(xx+yy)/2]))
for i in range(14):
    image=np.zeros((3,64,64))
    for sigma,amp in [(0.5,.15),(2.,.3),(5.,.45),(12.,.65)]:
        z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma),mode="reflect")
        z/=np.maximum(z.std(axis=(1,2),keepdims=True),1e-9)
        image+=amp*z
    image+=rng.normal(0,.25,size=(3,1,1))
    images.append(np.clip(image,-2,2))
images=np.asarray(images,dtype=np.float64)
np.save("/work/diagnostic_inputs.npy",images)
for i in range(4):
    np.save(f"/work/diagnostic_batch_{i}.npy",images[4*i:4*i+4])
print("Generated 16 fixed synthetic images, range",images.min(),images.max())
print("Largest submitted magnitude",max(float(np.max(np.abs(A[k]))) for k in A.files))

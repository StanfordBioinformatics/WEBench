# WHY: Prepare synthetic inputs for a non-fitting smoke test and record the selected file's hash.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(2026)
images=[]
for i,sigma in enumerate([0.6,1.5,3.0,6.0,9.0,12.0,4.0,7.0]):
    a=rng.normal(size=(3,64,64))
    a=gaussian_filter(a,sigma=(0,sigma,sigma),mode="reflect")
    a-=a.mean(axis=(1,2),keepdims=True)
    a/=np.maximum(a.std(axis=(1,2),keepdims=True),1e-8)
    a=0.75*a+rng.uniform(-0.4,0.4,size=(3,1,1))
    images.append(np.clip(a,-2,2))
np.save("/work/smoke_inputs.npy",np.asarray(images,dtype=np.float32))
A=np.load("/work/answer.npz")
assert set(A.files)=={"conv6_w","conv6_b","fc1_w","fc1_b"}
for name in A.files:
    assert A[name].dtype==np.float64
    assert np.all(np.isfinite(A[name])) and np.max(np.abs(A[name]))<=1e6
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer_sha256.txt","w").write(digest)
print("Frozen answer SHA256:",digest)
print("Smoke inputs:",np.asarray(images).shape)

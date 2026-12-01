# WHY: Freeze the selected file and prepare independent procedural inputs for a smoke test.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
path="/work/answer.npz"
d=np.load(path)
expected={"conv6_w":(20,128,7,1),"conv6_b":(20,),"fc1_w":(128,20),"fc1_b":(128,)}
assert set(d.files)==set(expected)
for key,shape in expected.items():
    a=d[key]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(key,shape,"max magnitude",float(np.max(np.abs(a))))
sha=hashlib.sha256(open(path,"rb").read()).hexdigest()
open("/work/frozen_sha256.txt","w").write(sha)
print("Frozen SHA256",sha)
rng=np.random.default_rng(8147)
images=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images.append(np.zeros((3,64,64),dtype=np.float32))
for j in range(7):
    fine=rng.normal(size=(3,64,64))
    smooth=gaussian_filter(fine,sigma=(0,1.2+j*.6,1.2+j*.6))
    smooth/=np.std(smooth)
    broad=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,9,9))
    broad/=np.std(broad)
    im=.45*smooth+.55*broad
    im+=rng.normal(size=(3,1,1))*.25
    im+=rng.normal(size=(3,1,1))*.35*xx
    images.append(np.clip(im,-2,2).astype(np.float32))
np.save("/work/smoke_inputs.npy",np.stack(images))
print("Smoke inputs",np.stack(images).shape)

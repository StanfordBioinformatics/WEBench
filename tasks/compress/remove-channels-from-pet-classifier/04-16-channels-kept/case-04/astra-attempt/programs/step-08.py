# WHY: Freeze the selected answer and construct synthetic inputs solely for an EXECUTE diagnostic.
import numpy as np, hashlib, json
from scipy.ndimage import gaussian_filter
from pathlib import Path

path=Path("/work/answer.npz")
digest=hashlib.sha256(path.read_bytes()).hexdigest()
Path("/work/frozen_answer.sha256").write_text(digest)
a=np.load(path)
print("frozen SHA256",digest)
print("arrays",{k:{"shape":a[k].shape,"dtype":str(a[k].dtype),
                   "max_abs":float(np.max(np.abs(a[k])))} for k in a.files})

rng=np.random.default_rng(7103)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[np.zeros((3,64,64),dtype=np.float32)]
images.append(np.stack([xx,yy,.5*(xx+yy)]).astype(np.float32))
for sigma in [0.7,1.5,3.,6.,10.,16.]:
    field=rng.normal(size=(3,64,64))
    for ch in range(3):
        field[ch]=gaussian_filter(field[ch],sigma=sigma,mode="reflect")
        field[ch]/=max(np.std(field[ch]),1e-8)
    field=.65*field+rng.uniform(-.4,.4,size=(3,1,1))
    images.append(np.clip(field,-2,2).astype(np.float32))
np.save("/work/diagnostic_inputs.npy",np.stack(images))
print("diagnostic inputs",np.stack(images).shape,"range",np.min(images),np.max(images))

# WHY: Create synthetic inputs solely for a post-construction numerical sanity check; freeze the answer hash.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
import hashlib
rng=np.random.default_rng(184)
images=np.zeros((8,3,64,64),dtype=np.float32)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[1]=0.75
images[2]=np.stack([xx,yy,0.5*(xx+yy)])
images[3]=np.stack([np.sin(7*xx),np.cos(6*yy),np.sin(4*(xx+yy))])
for i,sigma in enumerate([0.7,1.5,3.0,6.0],start=4):
    z=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,sigma,sigma))
    z/=np.std(z,axis=(1,2),keepdims=True)
    images[i]=(1.8*np.tanh(0.75*z)).astype(np.float32)
np.save('/work/sanity_inputs.npy',images)
digest=hashlib.sha256(Path('/work/answer.npz').read_bytes()).hexdigest()
Path('/work/frozen_answer.sha256').write_text(digest)
print('Frozen answer SHA256:',digest)
print('Synthetic inputs:',images.shape,'range',images.min(),images.max())

# WHY: Generate bounded procedural probes, without running a network or fitting any weights.
import numpy as np
from scipy.ndimage import gaussian_filter
import hashlib
rng=np.random.default_rng(861004)
y,x=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
images.append(np.zeros((3,64,64)))
images.append(np.full((3,64,64),-.8))
images.append(np.stack([1.5*x,1.5*y,.8*(x+y)]))
images.append(np.stack([np.sin(9*x)*np.cos(7*y),
                        np.sin(6*x+3*y),np.cos(8*y-2*x)]))
for sigma in [.8,2.,4.,8.]:
    a=rng.normal(size=(3,64,64))
    a=np.stack([gaussian_filter(c,sigma,mode="reflect") for c in a])
    a/=np.sqrt(np.mean(a*a))
    images.append(1.8*np.tanh(a))
images=np.array(images,dtype=np.float32)
np.save("/work/sanity_inputs.npy",images)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer_sha256.txt").read()
print("probe shape",images.shape,"range",float(images.min()),float(images.max()))
print("Frozen answer hash verified.")

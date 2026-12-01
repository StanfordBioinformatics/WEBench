# WHY: Create bounded synthetic inputs for a post-construction smoke test; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
import hashlib
rng=np.random.default_rng(314159)
images=[]
images.append(np.zeros((3,64,64)))
images.append(np.broadcast_to(np.array([0.4,0.05,-0.3])[:,None,None],(3,64,64)).copy())
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images.append(np.stack([xx,yy,0.5*(xx+yy)]))
images.append(np.stack([np.sin(5*xx),np.cos(4*yy),np.sin(3*(xx+yy))]))
for j in range(4):
    a=np.zeros((3,64,64))
    for scale,amp in [(0.6,0.2),(2.0,0.35),(6.0,0.6),(14.0,0.7)]:
        z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,scale,scale))
        z/=np.std(z,axis=(1,2),keepdims=True)+1e-12
        a+=amp*z
    blob=np.exp(-((xx-0.15*j+0.2)**2/(0.35+0.1*j)+(yy+0.1)**2/0.6))
    a+=rng.uniform(-0.8,0.8,size=(3,1,1))*blob
    images.append(1.8*np.tanh(a/1.8))
images=np.asarray(images,dtype=np.float32)
np.save("/work/smoke_inputs.npy",images)
print("input shape/range",images.shape,float(images.min()),float(images.max()))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("frozen answer SHA256",digest)

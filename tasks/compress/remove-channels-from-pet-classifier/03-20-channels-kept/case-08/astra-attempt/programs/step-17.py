# WHY: Create fixed synthetic inputs for EXECUTE only, and record the final file hash.
# This block does not run a network or alter the submitted weights.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(71037)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[np.zeros((3,64,64)),
        np.stack([1.5*xx,1.5*yy,.7*(xx+yy)])]
for scale in [1.0,2.5,5.0,9.0]:
    a=rng.normal(size=(3,64,64))
    a=gaussian_filter(a,sigma=(0,scale,scale))
    a=a/(np.std(a,axis=(1,2),keepdims=True)+1e-12)*.65
    a+=rng.uniform(-.5,.5,size=(3,1,1))
    images.append(np.clip(a,-2,2))
texture=.35*rng.normal(size=(3,64,64))
oval=((xx/.48)**2+((yy+.05)/.7)**2)<1
images.append(np.clip(texture+np.array([.6,.1,-.4])[:,None,None]*oval
                      +np.array([-.5,.2,.5])[:,None,None]*(~oval),-2,2))
images.append(np.clip(.4*rng.normal(size=(3,64,64))
                      +.65*np.sin(10*xx)[None,:,:]+.4*np.cos(7*yy)[None,:,:],-2,2))
images=np.asarray(images,dtype=np.float32)
np.save("/work/sanity_inputs.npy",images)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/final_sha256.txt","w").write(digest+"\n")
print("synthetic inputs",images.shape,"range",float(images.min()),float(images.max()))
print("fixed answer SHA256",digest)

# WHY: Create fixed synthetic diagnostic inputs and the specified darkened inputs; no network is run here.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(73219)
yy,xx=np.mgrid[0:64,0:64]
images=[]
images.append(np.full((3,64,64),-2,dtype=np.float32))
images.append(np.zeros((3,64,64),dtype=np.float32))
images.append(np.full((3,64,64),2,dtype=np.float32))
images.append(np.stack([2*xx/63-1,2*yy/63-1,(xx+yy)/63-1]).astype(np.float32))
for i in range(12):
    common=gaussian_filter(rng.normal(size=(64,64)),sigma=[1.5,3.,6.,10.][i%4])
    common=(common-common.mean())/(common.std()+1e-8)
    color=[]
    for c in range(3):
        detail=gaussian_filter(rng.normal(size=(64,64)),sigma=1.+(i%3))
        detail=(detail-detail.mean())/(detail.std()+1e-8)
        offset=[-.08,-.25,-.45][c]+rng.uniform(-.3,.3)
        color.append(offset+(.6+.05*i)*common+.22*detail)
    images.append(np.clip(np.stack(color),-2,2).astype(np.float32))
x=np.stack(images)
u=np.clip(x*np.float32(.25)+np.float32(.5),0,1)
dark=(u*u-np.float32(.5))/np.float32(.25)
np.save("/work/diagnostic_inputs.npy",x)
np.save("/work/diagnostic_dark_inputs.npy",dark)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest)
print("Diagnostic shapes:",x.shape,dark.shape)
print("Frozen answer SHA256:",digest)

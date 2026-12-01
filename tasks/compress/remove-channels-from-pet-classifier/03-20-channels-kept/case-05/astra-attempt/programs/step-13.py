# WHY: Create unlabeled synthetic smoke-test inputs after freezing the answer; do not evaluate any network here.
import numpy as np
from scipy.ndimage import gaussian_filter
import hashlib,json
rng=np.random.default_rng(1807)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=np.zeros((8,3,64,64),dtype=np.float32)
images[1]=np.array([.6,-.2,-.7])[:,None,None]
images[2]=np.stack([1.5*xx,1.2*yy,.7*(xx+yy)])
blob=np.exp(-3*(xx*xx+1.4*yy*yy))
images[3]=np.stack([1.2*blob-.4,.6*blob-.3,-.3*blob+.1])
for i in range(4,8):
    field=rng.normal(size=(3,64,64))
    field=gaussian_filter(field,sigma=(0,1.0+0.7*(i-4),1.0+0.7*(i-4)))
    field/=max(float(field.std()),1e-8)
    field=.55*field+rng.uniform(-.5,.5,(3,1,1))
    images[i]=np.clip(field,-2,2)
np.save("/work/smoke_inputs.npy",images)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
record=json.load(open("/work/design_record.json"))
assert digest==record["sha256"]
print("Frozen answer unchanged:",digest)
print("Smoke input shape/range:",images.shape,images.min(),images.max())

# WHY: Create fixed diagnostic inputs without evaluating any network; record the frozen submission hash.
import numpy as np
import hashlib
x=np.zeros((8,3,64,64),dtype=np.float32)
x[1]=-2
x[2]=2
r,c=np.mgrid[:64,:64]
x[3]=np.broadcast_to(np.linspace(-2,2,64,dtype=np.float32)[None,None,:],(3,64,64))
x[4,0]=(r/63*4-2); x[4,1]=(c/63*4-2); x[4,2]=((r+c)/126*4-2)
checker=(((r//8+c//8)%2)*4-2).astype(np.float32)
x[5]=checker
rng=np.random.default_rng(202606)
x[6]=np.clip(rng.normal(0,.75,(3,64,64)),-2,2)
x[7]=(((r+c)%2)*200-100).astype(np.float32)
np.save('/work/diagnostic_inputs.npy',x)
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
open('/work/frozen_sha256.txt','w').write(digest)
print('diagnostic inputs',x.shape,'range',x.min(),x.max())
print('frozen SHA256',digest)

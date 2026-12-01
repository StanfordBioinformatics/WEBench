# WHY: Prepare deterministic diagnostic inputs and record the frozen submission
# hash. This generates inputs only; it does not run a network.
import numpy as np, hashlib
yy,xx=np.mgrid[:64,:64]
x=np.zeros((8,3,64,64),dtype=np.float32)
x[1]=np.array([-.5,-.25,.25])[:,None,None]
x[2]=np.stack([(xx-31.5)/16,(yy-31.5)/16,(xx+yy-63)/32])
x[3]=np.tile((((xx//4+yy//4)%2)*4-2)[None],(3,1,1))
x[4]=np.stack([1.5*np.sin(xx/5),1.5*np.cos(yy/7),np.sin((xx+yy)/6)])
rng=np.random.default_rng(301)
x[5]=rng.normal(0,.75,(3,64,64)).astype(np.float32)
x[6]=rng.uniform(-2,2,(3,64,64)).astype(np.float32)
x[7]=np.tile((((xx+yy)%2)*200-100)[None],(3,1,1))
np.save("/work/smoke_inputs.npy",x)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_sha256.txt","w").write(digest+"\n")
print("Frozen answer SHA256:",digest)
print("Diagnostic inputs:",x.shape,"range",float(x.min()),float(x.max()))

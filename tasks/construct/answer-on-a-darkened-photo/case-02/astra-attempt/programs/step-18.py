# WHY: Prepare diagnostic inputs only, and record a checksum of the completed submission.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
y,x=np.mgrid[-1:1:64j,-1:1:64j]
inputs=[]
inputs.append(np.zeros((3,64,64)))
inputs.append(np.full((3,64,64),-1.0))
inputs.append(np.full((3,64,64),1.0))
inputs.append(np.broadcast_to(1.8*x,(3,64,64)).copy())
blob=np.exp(-3*(x*x+1.5*y*y))
inputs.append(np.stack([-1+2.5*blob,-1.2+2.2*blob,-1.4+1.8*blob]))
stripe=np.sin(12*x+4*y)*.3
inputs.append(np.stack([-.5+blob+stripe,-.2+1.3*blob+stripe,.1+1.5*blob+stripe]))
rng=np.random.default_rng(941)
base=gaussian_filter(rng.standard_normal((64,64)),2)
base/=base.std()
inputs.append(np.stack([.7*base-.1,.65*base-.3,.6*base-.5]))
inputs.append(np.stack([1.1*np.sin(5*x)*np.cos(5*y),
                        .9*np.sin(5*x+.3)*np.cos(5*y),
                        .7*np.sin(5*x+.6)*np.cos(5*y)]))
raw=np.clip(np.stack(inputs),-2,2).astype(np.float32)
dark=((np.clip(raw*.25+.5,0,1)**2-.5)/.25).astype(np.float32)
np.save("/work/diagnostic_raw.npy",raw)
np.save("/work/diagnostic_dark.npy",dark)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("frozen answer SHA256",digest)
print("diagnostic inputs",raw.shape,"range",float(raw.min()),float(raw.max()))

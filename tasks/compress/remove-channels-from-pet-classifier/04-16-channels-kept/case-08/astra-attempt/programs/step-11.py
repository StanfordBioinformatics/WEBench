# WHY: Write and freeze the selected weight-only design, validate its arrays, and prepare artificial sanity-check inputs.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,json,hashlib
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
from refined_factor import load_refined
f=load_refined()
z=np.load("/work/refined_best.npz")
x=z["x"]
arrays={name:np.ascontiguousarray(a,dtype=np.float64) for name,a in f.arrays(x).items()}
shapes={"conv6_w":(16,128,7,1),"conv6_b":(16,),"fc1_w":(128,16),"fc1_b":(128,)}
for name,a in arrays.items():
    assert a.shape==shapes[name]
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**arrays)
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
loss,V,t,C,res=f.components(x)
source=(f.F*ndtr(f.beta/f.gamma)[None,:])@f.A
candidate=(C*ndtr(t)[None,:])@arrays["conv6_w"].reshape(16,-1)
T=np.load("/work/weight_geometry.npz")["poolmap"]
pool=lambda M:(M.reshape(M.shape[0],128,7)@T).reshape(M.shape[0],-1)
audit={"sha256":sha,"tensor_loss":float(loss),"tensor_relative_residual":float(loss/f.constant),
       "weighted_pooled_linear_relative_residual":float(np.linalg.norm(f.outroot@pool(source-candidate))**2/
                                                       np.linalg.norm(f.outroot@pool(source))**2),
       "selection":"minimum fixed weight-only tensor objective; refined run 0",
       "frozen_before_execute":True}
open("/work/frozen_design.json","w").write(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
for name,a in arrays.items():
    print(name,a.shape,a.dtype,"maximum magnitude",float(np.max(np.abs(a))))
# Artificial inputs are used only for a post-freeze numerical sanity check.
rng=np.random.default_rng(7261)
u=np.linspace(-2,2,64,dtype=np.float32)
images=np.zeros((8,3,64,64),dtype=np.float32)
images[1]=2; images[2]=-2
images[3]=u[None,None,:]
images[4]=u[None,:,None]
yy,xx=np.meshgrid(np.linspace(0,2*np.pi,64),np.linspace(0,2*np.pi,64),indexing="ij")
for ch in range(3):
    images[5,ch]=1.5*np.sin((ch+1)*xx+.5*yy)
    images[6,ch]=np.tanh(np.sin(xx*(ch+1))+np.cos(yy*(ch+2)))
images[7]=rng.uniform(-2,2,(3,64,64)).astype(np.float32)
np.save("/work/sanity_inputs.npy",images)

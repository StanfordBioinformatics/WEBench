# WHY: Freeze the selected file and generate synthetic inputs for EXECUTE-only sanity checks.
import numpy as np, hashlib, json
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(20260817)
x=np.zeros((8,3,64,64),dtype=np.float32)
y,z=np.mgrid[-1:1:64j,-1:1:64j]
for i,sigma in enumerate([8,3,1],start=1):
    a=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    a=a/(a.std(axis=(1,2),keepdims=True)+1e-8)
    a=.55*a+rng.uniform(-.6,.6,size=(3,1,1))
    x[i]=np.clip(a,-2,2)
x[4]=rng.uniform(-2,2,size=(3,64,64))
x[5]=np.stack([.8*z+.3*np.sin(7*y),.5*y,.4*z-.4*y])
for i in [6,7]:
    mask=np.exp(-((z/.50)**4+(y/.72)**4))
    bg=np.array([.4,.2,-.3]) if i==6 else np.array([-.8,-.4,-.7])
    fg=np.array([-.2,-.7,-1.1]) if i==6 else np.array([1.3,1.2,1.0])
    texture=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,1,1))
    texture=texture/(texture.std()+1e-8)
    x[i]=np.clip(bg[:,None,None]*(1-mask)+fg[:,None,None]*mask+.17*texture,-2,2)
np.save("/work/sanity_inputs.npy",x)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
json.dump({"sha256":digest,"selection":"weight-only spatial tensor objective",
           "objective":19.060962575187887,"frozen_before_EXECUTE":True},
          open("/work/frozen_answer.json","w"),indent=2)
print("Frozen answer SHA256:",digest)
print("Synthetic inputs:",x.shape,x.dtype,"range",x.min(),x.max())

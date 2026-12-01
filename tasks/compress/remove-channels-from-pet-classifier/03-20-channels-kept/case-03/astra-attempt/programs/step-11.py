# WHY: Materialize the selected weight-only design and prepare diagnostic inputs without running a network.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
W=np.load("/work/weights.npz"); G=np.load("/work/geometry.npz")
Z=np.load("/work/selected_decomposition.npz")
answer={
    "conv6_w": (Z["Pmix"]@G["Q"]).reshape(20,128,7,1).astype(np.float64),
    "conv6_b": (Z["Pmix"]@G["qb"]+Z["t"]).astype(np.float64),
    "fc1_w": Z["B"].astype(np.float64),
    "fc1_b": (np.asarray(W["fc1_b"],dtype=np.float64)+Z["bias"]).astype(np.float64),
}
for name,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"maxabs",np.max(np.abs(a)))
np.savez("/work/answer.npz",**answer)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("Frozen SHA256",digest)
print("Selected trace-robust weight objective",float(Z["objective"]))

# Fixed synthetic textures, for diagnostics only; not optimization examples.
rng=np.random.default_rng(202604)
images=[]
yy,xx=np.mgrid[0:64,0:64]/63.
for i,sigma in enumerate([.5,1.,2.,4.,.7,1.5,3.,6.]):
    luminance=gaussian_filter(rng.normal(size=(64,64)),sigma)
    luminance/=np.std(luminance)
    rgb=rng.uniform(.25,.65,size=(3,1,1))+.17*luminance[None]
    color=gaussian_filter(rng.normal(size=(3,64,64)),(0,sigma*2,sigma*2))
    color/=np.std(color,axis=(1,2),keepdims=True)
    rgb+=.07*color
    if i>=4:
        blob=np.exp(-((xx-.5)**2/(.09+.02*(i-4))+(yy-.48)**2/.13))
        rgb+=rng.uniform(-.3,.3,size=(3,1,1))*blob
    images.append((np.clip(rgb,0,1)-.5)/.25)
np.save("/work/diagnostic_inputs.npy",np.asarray(images,dtype=np.float32))
print("Prepared 8 synthetic diagnostic textures; no network has run.")

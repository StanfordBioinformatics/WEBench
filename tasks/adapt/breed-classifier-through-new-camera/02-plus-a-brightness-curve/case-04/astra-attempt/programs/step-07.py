# WHY: Generate fixed diagnostic inputs and apply only the stated camera
# equations. This runs no network and does not modify the submitted weights.
import numpy as np
from scipy.ndimage import gaussian_filter
D = np.load("/work/source_arrays.npz")
rng = np.random.default_rng(20260317)
rr,cc = np.mgrid[:64,:64]
images = []
for i in range(16):
    field = np.zeros((64,64),dtype=np.float64)
    for scale,amp in [(12,1.0),(4,.55),(1,.25)]:
        z = gaussian_filter(rng.standard_normal((64,64)),scale,mode="reflect")
        z = (z-z.mean())/max(z.std(),1e-12)
        field += amp*z
    cx,cy = rng.uniform(20,44,size=2)
    rx,ry = rng.uniform(10,24,size=2)
    region = ((rr-cy)/ry)**2+((cc-cx)/rx)**2 < 1
    field += rng.choice([-1,1])*.8*region
    brightness = (-.8,-.25,.25,.8)[i%4]
    chroma = []
    for ch in range(3):
        z = gaussian_filter(rng.standard_normal((64,64)),5,mode="reflect")
        z = (z-z.mean())/max(z.std(),1e-12)
        chroma.append(.22*z)
    offsets = np.array([.12,-.04,-.22])+rng.normal(0,.10,size=3)
    p = 1/(1+np.exp(-(field[None,:,:]+brightness
                      +np.array(chroma)+offsets[:,None,None])))
    images.append(p)
p = np.stack(images)
M = D["cam_mix"]*D["cam_gain"][0]
u = .5+np.einsum("cd,ndhw->nchw",M,p-.5)
y = .5*(2*u)**D["cam_gamma"][None,:,None,None]
assert p.min()>=0 and p.max()<=1 and u.min()>=0 and u.max()<=1
np.save("/work/probe_source.npy",((p-.5)*4).astype(np.float32))
np.save("/work/probe_camera.npy",((y-.5)*4).astype(np.float32))
print("Prepared 16 procedural source/camera pairs.")
print("Input ranges:",(p.min(),p.max()),(y.min(),y.max()))

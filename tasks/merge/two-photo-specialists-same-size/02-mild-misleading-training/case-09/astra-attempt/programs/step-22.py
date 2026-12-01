# WHY: Create fixed procedural diagnostic images; no network computation or fitting is performed.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(81023)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=[]
for i in range(8):
    common=np.zeros((64,64))
    chroma=np.zeros((3,64,64))
    for sigma,amp in [(0.6,.12),(1.5,.2),(4,.35),(10,.4)]:
        z=gaussian_filter(rng.normal(size=(64,64)),sigma)
        common+=amp*z/(z.std()+1e-12)
        for c in range(3):
            z=gaussian_filter(rng.normal(size=(64,64)),sigma)
            chroma[c]+=amp*z/(z.std()+1e-12)
    tex=.75*common[None]+.25*chroma
    tex=tex/(tex.std()+1e-12)
    img=(.45+.08*(i%4))*tex
    img+=rng.uniform(-.45,.45,(3,1,1))
    ellipse=np.exp(-((xx/.55)**4+((yy+.05)/.72)**4)*2)
    foreground=np.array([.4,.1,-.25])[:,None,None]*((-1)**i)
    img+=ellipse[None]*foreground
    img+=.25*(xx*np.cos(i)+yy*np.sin(i))[None]
    images.append(np.clip(img,-2,2))
images=np.stack(images).astype(np.float64)
np.save("/work/structured_probes.npy",images)
print("Input means",images.mean(axis=(1,2,3)))
print("Input standard deviations",images.std(axis=(1,2,3)))

# WHY: Generate independent synthetic diagnostics without using any network or outside data.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(19037)
images=list(np.load("/work/diagnostic_inputs.npy"))
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
for k in range(11):
    sigma=[0.7,1.2,2.5,5.0][k%4]
    noise=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    noise/=max(float(noise.std()),1e-8)
    angle=rng.uniform(0,np.pi)
    axis=np.cos(angle)*xx+np.sin(angle)*yy
    if k%3==0:
        pattern=np.sin((8+3*k)*axis+2*np.sin(5*yy))
    elif k%3==1:
        coarse=rng.uniform(-1,1,(8,8))
        pattern=zoom(coarse,8,order=1)
    else:
        spots=gaussian_filter(rng.normal(size=(64,64)),sigma=1.5)
        pattern=np.tanh(10*spots)
    ellipse=np.exp(-((xx-rng.uniform(-.3,.3))**2/.55+(yy-rng.uniform(-.3,.3))**2/.85)*2)
    foreground=rng.uniform(-1.5,1.5,(3,1,1))
    background=rng.uniform(-1.5,1.5,(3,1,1))
    image=foreground*ellipse+background*(1-ellipse)+0.5*noise+0.65*pattern
    images.append(np.clip(image,-2,2))
images=np.asarray(images,dtype=np.float64)
assert images.shape==(16,3,64,64)
np.save("/work/final_diagnostics.npy",images)
for i in range(4):
    np.save(f"/work/final_probe_{i}.npy",images[i*4:(i+1)*4])
print("Saved 16 fixed synthetic probes in four batches.")

# WHY: Generate diagnostic images for EXECUTE only; no network is evaluated here.
import numpy as np
rng=np.random.default_rng(7041)
y,x=np.mgrid[-1:1:64j,-1:1:64j]
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=np.array([0.8,-0.4,0.2],dtype=np.float32)[:,None,None]
images[2]=np.stack([1.8*x,1.8*y,1.2*(x+y)/2])
images[3]=rng.uniform(-2,2,size=(3,64,64))
images[4]=np.stack([
    1.2*np.sin(7*x+3*y)*np.cos(4*y),
    1.4*np.cos(5*x-6*y),
    1.1*np.sin(8*(x*x+y*y))
])
np.save("/work/probe_images.npy",images)
print("Saved",images.shape,"range",images.min(),images.max())

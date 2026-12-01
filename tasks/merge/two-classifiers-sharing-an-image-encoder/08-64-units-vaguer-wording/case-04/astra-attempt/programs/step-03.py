# WHY: Prepare five synthetic images solely for checking the already-constructed head through EXECUTE; no network is run here.
import numpy as np
rng=np.random.default_rng(202602)
images=np.zeros((5,3,64,64),dtype=np.float64)
images[0].fill(-2)
images[1].fill(0)
images[2].fill(2)
images[3]=rng.uniform(-2,2,size=(3,64,64))
y,x=np.mgrid[0:64,0:64]
images[4,0]=2*np.sin(2*np.pi*x/32)
images[4,1]=2*np.cos(2*np.pi*y/48)
images[4,2]=2*np.sin(2*np.pi*(x+y)/64)
np.save("/work/sanity_images.npy",images)
print("Saved",images.shape,"range",images.min(),images.max())

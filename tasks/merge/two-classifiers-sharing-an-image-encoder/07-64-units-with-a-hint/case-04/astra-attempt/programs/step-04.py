# WHY: Generate synthetic images solely for EXECUTE verification of the already-fixed algebraic construction.
import numpy as np
rng=np.random.default_rng(202607)
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=2.
images[2]=-2.
images[3]=rng.uniform(-2.,2.,size=(3,64,64))
y,x=np.mgrid[0:64,0:64]
images[4,0]=2.*np.sin(x/9.)*np.cos(y/13.)
images[4,1]=2.*np.cos(x/11.+y/17.)
images[4,2]=2.*np.sin(y/7.)
np.save('/work/sanity_images.npy',images)
print('Saved',images.shape,'range',float(images.min()),float(images.max()))

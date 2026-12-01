# WHY: Prepare unlabelled procedural backgrounds for EXECUTE to measure one shared fc1 direction.
import numpy as np
rng = np.random.default_rng(317)
images = []
for rgb in [(0,0,0), (-1,-1,-1), (1,1,1),
            (.8,-.4,-.4), (-.4,.8,-.4), (-.4,-.4,.8),
            (.6,.3,-.5), (-.5,.3,.6)]:
    images.append(np.broadcast_to(np.array(rgb)[:,None,None], (3,64,64)).copy())
fy = np.fft.fftfreq(64)[:,None]
fx = np.fft.rfftfreq(64)[None,:]
radius2 = fx*fx + fy*fy
for j in range(8):
    noise = rng.normal(size=(3,64,64))
    spectrum = np.fft.rfft2(noise, axes=(-2,-1))
    filt = (radius2 + (1/64)**2)**(-0.5)
    filt[0,0] = 0
    texture = np.fft.irfft2(spectrum*filt, s=(64,64), axes=(-2,-1))
    texture /= texture.std(axis=(-2,-1), keepdims=True)
    texture = .6*texture + rng.uniform(-.35,.35,size=(3,1,1))
    images.append(np.clip(texture, -2, 2))
images = np.asarray(images, dtype=np.float64)
np.save("/work/background_probes.npy", images.reshape(16,-1))
print("Saved", images.shape, "range", images.min(), images.max())

# WHY: Create diagnostic inputs only; no network is run and no weights are fitted.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(1731)
images = []
for sigma in [0.0, 1.0, 3.0, 8.0]:
    x = rng.normal(size=(3,64,64))
    if sigma:
        x = gaussian_filter(x, sigma=(0,sigma,sigma), mode="reflect")
    x = x / np.sqrt(np.mean(x*x))
    images.append(1.6*np.tanh(x))
yy,xx = np.mgrid[-1:1:64j,-1:1:64j]
images.append(np.stack([1.6*np.sin(6*xx), 1.6*np.cos(8*yy), np.sin(5*(xx+yy))]))
images.append(np.stack([xx,yy,0.7*(xx+yy)]))
images.append(np.zeros((3,64,64)))
images.append(np.ones((3,64,64)))
np.save("/work/diagnostic_inputs.npy", np.asarray(images,dtype=np.float32))
print("Saved", np.asarray(images).shape)

# WHY: Generate deterministic input fixtures in the reconstruction's exact
# subspace. This evaluates only image-space algebra, not network layers.
import numpy as np
from scipy.ndimage import gaussian_filter
Z = np.load("/work/reconstruction.npz")
A, d, Sigma, mu = Z["A"], Z["d"], Z["Sigma"], Z["mu"]
active = np.flatnonzero(np.any(A != 0,axis=1))
Q = np.linalg.qr(Sigma@A[active].T,mode="reduced")[0]
rng = np.random.default_rng(50817)

def unpack(patches):
    return patches.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)

images = []
for j,amplitude in enumerate([0.0,0.35,0.8,1.2]):
    coeff = rng.normal(size=(9,32,32))
    if j == 1:
        coeff = gaussian_filter(coeff,sigma=(0,2,2))
    delta = Q@coeff.reshape(9,-1)
    delta *= amplitude/max(np.max(np.abs(delta)),1e-12)
    photo = mu[:,None]+delta
    camera = A@photo+d[:,None]
    assert np.max(np.abs(photo)) < 2
    images.extend([unpack(photo),unpack(camera)])
inputs = np.asarray(images,dtype=np.float32)
np.save("/work/validation_inputs.npy",inputs)
print("Saved",inputs.shape,"standardized fixtures.")
print("Compare source indices [0,2,4,6] with candidate indices [1,3,5,7].")
print("Input range:",float(inputs.min()),float(inputs.max()))

# WHY: Examine filter structure and frequency-domain weight statistics; no images or network activations are computed.
import numpy as np
z = np.load("/work/source_weights.npz")
w, v = z["conv1_w"], z["conv2_w"]
np.set_printoptions(precision=3, suppress=True, linewidth=140)
lum = w.sum(axis=1) / np.sqrt(3)
for i in range(32):
    print("filter", i, "RGB sums", w[i].sum(axis=(1,2)),
          "luminance fraction", round(float(np.linalg.norm(lum[i])**2 / np.linalg.norm(w[i])**2), 3),
          "conv2 column norm", round(float(np.linalg.norm(v[:,i])),3))
    print(lum[i])
# Spatial autocorrelation of the weights (not of any inputs).
for d in range(1,5):
    print("horizontal weight correlation", d,
          float(np.sum(w[:,:,:,:-d]*w[:,:,:,d:]) /
                np.sqrt(np.sum(w[:,:,:,:-d]**2)*np.sum(w[:,:,:,d:]**2))))
print("first-layer singular values", np.linalg.svd(w.reshape(32,45), compute_uv=False))

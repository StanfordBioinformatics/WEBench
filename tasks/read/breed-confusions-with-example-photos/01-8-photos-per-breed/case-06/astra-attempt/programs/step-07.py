# WHY: Prepare fixed, breed-preserving views of supplied photos for EXECUTE, without network computation.
import numpy as np
from scipy.ndimage import zoom
photos = np.asarray(W["photos"], dtype=np.float32)
crop = zoom(photos[:, :, 4:60, 4:60], (1, 1, 64/56, 64/56), order=1, prefilter=False)
views = {
    "flip": photos[:, :, :, ::-1],
    "crop": crop,
    "cropflip": crop[:, :, :, ::-1],
}
for name, images in views.items():
    assert images.shape == (64,3,64,64)
    for k in range(4):
        np.save(f"/work/{name}_{k}.npy", np.ascontiguousarray(images[16*k:16*k+16]).reshape(16,-1))
print("Prepared horizontal reflections, centered 56-to-64 crops, and reflected crops.")

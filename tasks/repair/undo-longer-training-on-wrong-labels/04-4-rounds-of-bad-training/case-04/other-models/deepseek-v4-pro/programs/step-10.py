# WHY: Generate 16 random images to see the logit distribution of the source network.
import numpy as np
# Random images: pixel values in [0,255], then standardize
# We'll generate random normal pixel values in standardized space maybe.
# Actually, we can generate random images in pixel space [0,255], then standardize.
# Let's generate random uniform pixels in [0,1] scaled to 0..255, then standardize.
np.random.seed(42)
n = 16
pixels = np.random.uniform(0, 255, (n, 3, 64, 64)).astype(np.float64)
# standardize: (pixel/255 - 0.5)/0.25
x = (pixels/255.0 - 0.5)/0.25
np.save('/work/random16.npy', x)
print("Generated 16 random images, shape:", x.shape)
print("Pixel range:", x.min(), x.max())

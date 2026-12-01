# WHY: Create a few synthetic test images and their blurred versions to see how the source network reacts to blur.
import numpy as np
from scipy.ndimage import convolve1d

# Create 4 test images (3,64,64) in [0,1]
images = []
# 1. Random noise
np.random.seed(0)
img1 = np.random.rand(3, 64, 64).astype(np.float64)
images.append(img1)
# 2. Horizontal gradient
img2 = np.zeros((3, 64, 64), dtype=np.float64)
for c in range(3):
    img2[c] = np.linspace(0, 1, 64).reshape(1, -1) * np.ones((64, 1))
images.append(img2)
# 3. Checkerboard
img3 = np.zeros((3, 64, 64), dtype=np.float64)
check = np.indices((64, 64)).sum(axis=0) % 2
for c in range(3):
    img3[c] = check
images.append(img3)
# 4. "Natural" smooth blobs
img4 = np.zeros((3, 64, 64), dtype=np.float64)
for c in range(3):
    x = np.random.randn(64, 64) * 0.5
    # smooth
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(x, sigma=3.0)
    x = (x - x.min()) / (x.max() - x.min())
    img4[c] = x
images.append(img4)

images = np.array(images)  # (4,3,64,64)
print("Images shape:", images.shape)

# Apply camera blur only (h separable) with reflect padding
h = W['cam_blur'].astype(np.float64)
h = h / h.sum()
blurred = np.empty_like(images)
for i in range(4):
    for c in range(3):
        # reflect pad
        pad = 5
        p_pad = np.pad(images[i,c], pad, mode='reflect')
        temp = convolve1d(p_pad, h, axis=0, mode='constant')
        temp = convolve1d(temp, h, axis=1, mode='constant')
        blurry = temp[pad:-pad, pad:-pad]
        blurred[i,c] = blurry

# Standardize: x = (v - 0.5)/0.25 -> flatten in C,H,W order
def standardize(img_set):
    # img_set: (N,3,64,64) in [0,1]
    x = (img_set - 0.5) / 0.25
    # flatten to (N, 12288) in C,H,W order
    N = img_set.shape[0]
    x_flat = x.reshape(N, -1)  # This is C,H,W? reshape default is C,H,W if array is (N,3,64,64). That's correct.
    return x_flat

x_orig = standardize(images)
x_blur = standardize(blurred)

# Stack both for EXECUTE: first 4 are original, next 4 are blurred
x_all = np.concatenate([x_orig, x_blur], axis=0)
print("x_all shape:", x_all.shape)
np.save('/work/test_images.npy', x_all)
print("Saved test_images.npy")

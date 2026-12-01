# WHY: Explore the effect of the camera on the source network's outputs using synthetic test images.
# We'll create a few simple images, apply the camera (with zero noise), and run the source network on both original and camera images via EXECUTE.
import numpy as np

# Camera parameters
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

def apply_camera(p, noise=None):
    # p: [3, 64, 64] in [0,1]
    # blur: separable, reflect padding
    from scipy.ndimage import convolve1d
    # blur along height then width
    b = np.zeros_like(p)
    for c in range(3):
        # along height (axis=1)
        temp = convolve1d(p[c], cam_blur, axis=0, mode='reflect')
        # along width (axis=2)
        b[c] = convolve1d(temp, cam_blur, axis=1, mode='reflect')
    # color mix and gain
    A = cam_gain * cam_mix  # 3x3
    # u = 0.5 + A @ (b - 0.5) at each pixel
    # reshape b to (3, 4096) for matmul
    b_flat = b.reshape(3, -1)  # 3 x 4096
    u_flat = 0.5 + A @ (b_flat - 0.5)
    u = u_flat.reshape(3, 64, 64)
    # noise
    if noise is None:
        noise = np.random.randn(*u.shape)
    v = np.clip(u + noise * np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u), 0, 1)
    # gamma
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3,1,1)
    return y

# Create test images
images_p = []
# 1. constant mid-gray
images_p.append(0.5 * np.ones((3,64,64)))
# 2. constant red (1,0,0)
img = np.zeros((3,64,64))
img[0] = 1.0
images_p.append(img)
# 3. constant blue (0,0,1)
img = np.zeros((3,64,64))
img[2] = 1.0
images_p.append(img)
# 4. horizontal ramp from 0 to 1
img = np.zeros((3,64,64))
ramp = np.linspace(0,1,64).reshape(1,1,64)
img[:] = ramp
images_p.append(img)
# 5. vertical ramp
img = np.zeros((3,64,64))
ramp = np.linspace(0,1,64).reshape(1,64,1)
img[:] = ramp
images_p.append(img)
# 6. random noise
np.random.seed(42)
img = np.random.rand(3,64,64)
images_p.append(img)

# Apply camera with zero noise
images_y = []
for p in images_p:
    y = apply_camera(p, noise=np.zeros((3,64,64)))
    images_y.append(y)

# Stack into batch for EXECUTE: need shape (n, 3, 64, 64) or (n, 12288)
# EXECUTE accepts images as [3,64,64] or flattened. Let's use [n,3,64,64].
p_batch = np.array(images_p)  # (6, 3, 64, 64)
y_batch = np.array(images_y)

# We'll run EXECUTE on both batches with source network.
# But we can only submit one call per action. We'll do two passes? Actually one call can run multiple networks and multiple inputs.
# Let's do one call with networks=["source"] and inputs both p_batch and y_batch? But the "inputs" field is a single array or list of arrays. We can give a list of inputs? The spec says: "inputs": [[...], ...] or "/work/<inputs>.npy" or {"set": "<name>", "index": [i, ...]}. So we can pass a list of arrays. We'll save the batches to .npy files and pass them.
np.save('/work/p_batch.npy', p_batch)
np.save('/work/y_batch.npy', y_batch)
print("Saved p_batch and y_batch")
print("p_batch shape:", p_batch.shape)
print("y_batch shape:", y_batch.shape)

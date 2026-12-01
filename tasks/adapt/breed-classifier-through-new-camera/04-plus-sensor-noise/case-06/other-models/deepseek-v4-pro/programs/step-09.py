# WHY: Compute the full camera transformation (no noise) on test images to see its effect on source outputs.
import numpy as np
from scipy.ndimage import convolve1d

# Reload test images from saved file or regenerate
np.random.seed(0)
images = []
img1 = np.random.rand(3, 64, 64).astype(np.float64)
images.append(img1)
img2 = np.zeros((3, 64, 64), dtype=np.float64)
for c in range(3):
    img2[c] = np.linspace(0, 1, 64).reshape(1, -1) * np.ones((64, 1))
images.append(img2)
img3 = np.zeros((3, 64, 64), dtype=np.float64)
check = np.indices((64, 64)).sum(axis=0) % 2
for c in range(3):
    img3[c] = check
images.append(img3)
img4 = np.zeros((3, 64, 64), dtype=np.float64)
for c in range(3):
    x = np.random.randn(64, 64) * 0.5
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(x, sigma=3.0)
    x = (x - x.min()) / (x.max() - x.min())
    img4[c] = x
images.append(img4)
images = np.array(images)

cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_blur = W['cam_blur']
h = cam_blur / cam_blur.sum()

def apply_camera_deterministic(p_imgs):
    N, C, H, W = p_imgs.shape
    # blur
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[i,c] = temp[pad:-pad, pad:-pad]
    # color mix + gain
    A = cam_gain * cam_mix
    b_centered = b - 0.5
    # apply A per pixel: shape (N,3,H,W) -> (N*H*W,3)
    b_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)
    u_flat = b_flat @ A.T + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    # clip
    u = np.clip(u, 0.0, 1.0)
    # gamma
    y = np.empty_like(u)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * u[:,c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera_deterministic(images)

# Standardize both
x_orig = (images - 0.5) / 0.25
x_cam = (y_imgs - 0.5) / 0.25
x_all = np.concatenate([x_orig.reshape(4, -1), x_cam.reshape(4, -1)], axis=0)
np.save('/work/test_camera.npy', x_all)
print("Saved test_camera.npy")

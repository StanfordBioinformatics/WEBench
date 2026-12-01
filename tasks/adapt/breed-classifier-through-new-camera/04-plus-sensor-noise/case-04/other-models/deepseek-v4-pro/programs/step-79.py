# WHY: Compute CORAL transformation from the 38-image set and apply to fc2 weights.
import numpy as np
from scipy.linalg import sqrtm

# Load the 38-image logits (clean and camera zero-noise) we previously saved.
pass1 = np.load('/work/pass_1.npz')['source__outputs']  # clean simple (6)
pass2 = np.load('/work/pass_2.npz')['source__outputs']  # camera simple (6)
pass3 = np.load('/work/pass_3.npz')['source__outputs']  # clean synth (16)
pass5 = np.load('/work/pass_5.npz')['source__outputs']  # camera synth y0 (16)
pass8 = np.load('/work/pass_8.npz')['source__outputs']  # clean diverse (16)
pass11 = np.load('/work/pass_11.npz')['source__outputs']  # camera diverse y0 (16)

clean = np.concatenate([pass1, pass3, pass8], axis=0)  # (38, 12)
camera = np.concatenate([pass2, pass5, pass11], axis=0)  # (38, 12)

# Compute means
mu_clean = np.mean(clean, axis=0)
mu_camera = np.mean(camera, axis=0)

# Compute covariances
cov_clean = np.cov(clean, rowvar=False)  # 12x12
cov_camera = np.cov(camera, rowvar=False)

# Regularize for invertibility
eps = 1e-4
cov_clean_reg = cov_clean + eps * np.eye(12)
cov_camera_reg = cov_camera + eps * np.eye(12)

# Compute matrix square roots
sqrt_clean = sqrtm(cov_clean_reg)
# For cov_camera, we need inverse square root
inv_sqrt_camera = np.linalg.inv(sqrtm(cov_camera_reg))

# A = sqrt_clean @ inv_sqrt_camera
A = sqrt_clean @ inv_sqrt_camera
# Ensure real
A = np.real(A)

# Bias correction
d = mu_clean - A @ mu_camera

print("A:\n", A)
print("d:", d)

# Apply to fc2 weights
old_fc2_w = W['fc2_w']  # (12, 128)
old_fc2_b = W['fc2_b']  # (12,)

new_fc2_w = A @ old_fc2_w
new_fc2_b = A @ old_fc2_b + d

print("new_fc2_w max abs:", np.max(np.abs(new_fc2_w)))
print("new_fc2_b:", new_fc2_b)

# Check agreement on training set
camera_transformed = (A @ camera.T).T + d  # apply to training camera logits
cls_cam_trans = np.argmax(camera_transformed, axis=1)
cls_clean = np.argmax(clean, axis=1)
print("Training agreement (CORAL):", np.mean(cls_cam_trans == cls_clean))

# Save candidate
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'fc2_w':
        candidate[name] = new_fc2_w
    elif name == 'fc2_b':
        candidate[name] = new_fc2_b
    else:
        candidate[name] = W[name].copy()

np.savez('/work/candidate_coral.npz', **candidate)
print("Saved candidate_coral.npz")

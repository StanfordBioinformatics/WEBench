# WHY: Fit a ridge regression from source(camera) logits to source(clean) logits on all 70 available paired images.
import numpy as np

# Collect all pairs (clean, camera)
clean_list = []
camera_list = []

# simple test (6)
pass1 = np.load('/work/pass_1.npz')['source__outputs']
pass2 = np.load('/work/pass_2.npz')['source__outputs']
clean_list.append(pass1)
camera_list.append(pass2)

# synth (16)
pass3 = np.load('/work/pass_3.npz')['source__outputs']
pass5 = np.load('/work/pass_5.npz')['source__outputs']
clean_list.append(pass3)
camera_list.append(pass5)

# diverse y0 (16)
pass8 = np.load('/work/pass_8.npz')['source__outputs']
pass11 = np.load('/work/pass_11.npz')['source__outputs']
clean_list.append(pass8)
camera_list.append(pass11)

# diverse yn (16)
pass9 = np.load('/work/pass_9.npz')['source__outputs']
clean_list.append(pass8)  # same clean
camera_list.append(pass9)

# measure_yn_0 (16)
pass15 = np.load('/work/pass_15.npz')['source__outputs']  # measure_p_0
pass27 = np.load('/work/pass_27.npz')['source__outputs']  # measure_yn_0
clean_list.append(pass15)
camera_list.append(pass27)

clean = np.concatenate(clean_list, axis=0)  # (70, 12)
camera = np.concatenate(camera_list, axis=0)

print("Total pairs:", clean.shape[0])

# Ridge regression: P ≈ camera @ M + d
# We'll use cross-validation to choose alpha? Just use a small alpha.
# Standardize? Let's do simple least squares with a small ridge penalty.
# We want to predict clean from camera. We'll fit a separate model for each class? Or a full 12x12 matrix.
# camera: (N, 12), clean: (N, 12)
# Solve: camera_aug = [camera, ones] -> W (13x12)
camera_aug = np.hstack([camera, np.ones((camera.shape[0], 1))])

# Ridge penalty
alpha = 0.1
I = np.eye(13)
I[-1, -1] = 0  # don't penalize bias
# Solve (camera_aug^T camera_aug + alpha I) W = camera_aug^T clean
W = np.linalg.solve(camera_aug.T @ camera_aug + alpha * I, camera_aug.T @ clean)

M = W[:-1, :].T  # 12x12
d = W[-1, :]     # 12

# Evaluate on training set
pred = camera_aug @ W
cls_pred = np.argmax(pred, axis=1)
cls_clean = np.argmax(clean, axis=1)
train_acc = np.mean(cls_pred == cls_clean)
print("Training accuracy:", train_acc)
print("Number of training samples:", clean.shape[0])
print("Agreements per class:", np.sum(cls_pred == cls_clean))

# Apply to fc2 weights
old_fc2_w = W['fc2_w']
old_fc2_b = W['fc2_b']

new_fc2_w = M @ old_fc2_w
new_fc2_b = M @ old_fc2_b + d

print("new_fc2_w max abs:", np.max(np.abs(new_fc2_w)))
print("new_fc2_b:", new_fc2_b)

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

np.savez('/work/candidate_ridge.npz', **candidate)
print("Saved candidate_ridge.npz")

# WHY: Fix the ridge regression fit and create candidate_ridge.npz for submission.
import numpy as np

# Load weights dict
weights = W  # the global dict

# Collect paired logits (clean, camera)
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
clean_list.append(pass8)
camera_list.append(pass9)

# measure_yn_0 (16)
pass15 = np.load('/work/pass_15.npz')['source__outputs']
pass27 = np.load('/work/pass_27.npz')['source__outputs']
clean_list.append(pass15)
camera_list.append(pass27)

clean = np.concatenate(clean_list, axis=0)
camera = np.concatenate(camera_list, axis=0)

print("Total training pairs:", clean.shape[0])

# Ridge regression
camera_aug = np.hstack([camera, np.ones((camera.shape[0], 1))])
alpha = 0.1
I = np.eye(13)
I[-1, -1] = 0  # don't penalize bias
W_ridge = np.linalg.solve(camera_aug.T @ camera_aug + alpha * I, camera_aug.T @ clean)
M = W_ridge[:-1, :].T  # 12x12
d = W_ridge[-1, :]     # 12

# Apply to fc2 weights
old_fc2_w = weights['fc2_w']
old_fc2_b = weights['fc2_b']
new_fc2_w = M @ old_fc2_w
new_fc2_b = M @ old_fc2_b + d

print("new_fc2_w max abs:", np.max(np.abs(new_fc2_w)))
print("new_fc2_b:", new_fc2_b)

# Check magnitude limit
assert np.max(np.abs(new_fc2_w)) < 1e6
assert np.max(np.abs(new_fc2_b)) < 1e6

# Save candidate
candidate = {}
for name in weights.keys():
    if name.startswith('cam_'):
        continue
    if name == 'fc2_w':
        candidate[name] = new_fc2_w
    elif name == 'fc2_b':
        candidate[name] = new_fc2_b
    else:
        candidate[name] = weights[name].copy()

np.savez('/work/answer.npz', **candidate)
print("Saved /work/answer.npz")

# Quick check on training set
pred = camera_aug @ W_ridge
cls_pred = np.argmax(pred, axis=1)
cls_clean = np.argmax(clean, axis=1)
print("Training accuracy:", np.mean(cls_pred == cls_clean))

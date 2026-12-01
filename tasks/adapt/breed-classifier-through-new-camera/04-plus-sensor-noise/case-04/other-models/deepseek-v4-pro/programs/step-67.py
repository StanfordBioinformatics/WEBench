# WHY: Measure the mean logit difference u (camera - clean) on the 38-image set, then apply projection P = I - u u^T / ||u||^2 to fc2 weights.
import numpy as np

# Load data
pass1 = np.load('/work/pass_1.npz')['source__outputs']  # clean simple
pass2 = np.load('/work/pass_2.npz')['source__outputs']  # camera simple
pass3 = np.load('/work/pass_3.npz')['source__outputs']  # clean synth
pass5 = np.load('/work/pass_5.npz')['source__outputs']  # camera synth y0
pass8 = np.load('/work/pass_8.npz')['source__outputs']  # clean diverse
pass11 = np.load('/work/pass_11.npz')['source__outputs']  # camera diverse y0

clean = np.concatenate([pass1, pass3, pass8], axis=0)
camera = np.concatenate([pass2, pass5, pass11], axis=0)
diff = camera - clean  # (38, 12)

# Mean difference direction
u = np.mean(diff, axis=0)  # shape (12,)
print("u (mean logit diff):", u)
print("norm u:", np.linalg.norm(u))

# Projection matrix P = I - u u^T / ||u||^2
P = np.eye(12) - np.outer(u, u) / np.dot(u, u)

# Apply to fc2 weights
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

new_fc2_w = P @ fc2_w
new_fc2_b = P @ fc2_b

print("new_fc2_w max abs:", np.max(np.abs(new_fc2_w)))
print("new_fc2_b:", new_fc2_b)

# Check agreement on training set
logits_new = (P @ camera.T).T  # apply projection to camera logits
cls_new = np.argmax(logits_new, axis=1)
cls_clean = np.argmax(clean, axis=1)
print("Agreement after projection on training set:", np.mean(cls_new == cls_clean))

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

np.savez('/work/candidate_project_u.npz', **candidate)
print("Saved candidate_project_u.npz")

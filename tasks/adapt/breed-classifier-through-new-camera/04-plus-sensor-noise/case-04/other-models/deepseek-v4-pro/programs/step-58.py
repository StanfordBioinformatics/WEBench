# WHY: Create candidate with linear logit correction from the 38-sample fit.
import numpy as np

# Load the previously fitted W (13x12)
# We computed W in block 35. Let's redo the fit using the saved data.
pass1 = np.load('/work/pass_1.npz')['source__outputs']
pass2 = np.load('/work/pass_2.npz')['source__outputs']
pass3 = np.load('/work/pass_3.npz')['source__outputs']
pass5 = np.load('/work/pass_5.npz')['source__outputs']
pass8 = np.load('/work/pass_8.npz')['source__outputs']
pass11 = np.load('/work/pass_11.npz')['source__outputs']

Y = np.concatenate([pass2, pass5, pass11], axis=0)
P = np.concatenate([pass1, pass3, pass8], axis=0)
Y_aug = np.hstack([Y, np.ones((Y.shape[0], 1))])
W_ls, _, _, _ = np.linalg.lstsq(Y_aug, P, rcond=None)
L = W_ls[:-1, :].T  # 12x12
d = W_ls[-1, :]      # 12

# Load original fc2 weights
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)

# New weights
new_fc2_w = L @ fc2_w  # (12, 128)
new_fc2_b = L @ fc2_b + d  # (12,)

print("new_fc2_w max abs:", np.max(np.abs(new_fc2_w)))
print("new_fc2_b:", new_fc2_b)

# Check if entries exceed 1e6
assert np.max(np.abs(new_fc2_w)) < 1e6
assert np.max(np.abs(new_fc2_b)) < 1e6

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

np.savez('/work/candidate_linear_map.npz', **candidate)
print("Saved candidate_linear_map.npz")

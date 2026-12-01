# WHY: Compute the average logit difference between source on clean images and source on camera images (zero noise) across all generated test sets, then adjust fc2_bias.
import numpy as np

# Load all source outputs on clean and camera images we have so far.
# We have: simple test (6 images): pass1 (p), pass2 (y)
# synth (16 images): pass3 (p), pass5 (y0)
# diverse (16 images): pass8 (p), pass11 (y0)

# Combine all clean logits
clean_logits = []
camera_logits = []

# simple test
pass1 = np.load('/work/pass_1.npz')
pass2 = np.load('/work/pass_2.npz')
clean_logits.append(pass1['source__outputs'])
camera_logits.append(pass2['source__outputs'])

# synth
pass3 = np.load('/work/pass_3.npz')
pass5 = np.load('/work/pass_5.npz')
clean_logits.append(pass3['source__outputs'])
camera_logits.append(pass5['source__outputs'])

# diverse
pass8 = np.load('/work/pass_8.npz')
pass11 = np.load('/work/pass_11.npz')
clean_logits.append(pass8['source__outputs'])
camera_logits.append(pass11['source__outputs'])

clean = np.concatenate(clean_logits, axis=0)  # (6+16+16, 12) = (38,12)
camera = np.concatenate(camera_logits, axis=0)
print("Combined shape:", clean.shape)

# Compute mean logit difference (camera - clean)
diff = camera - clean
mean_diff = np.mean(diff, axis=0)
print("Mean logit diff (camera - clean):", mean_diff)

# We want new_network(y) ≈ clean. If we set new_network = source, new_network(y) = camera.
# So we want to subtract mean_diff from the logits of source on camera.
# We can do this by adjusting fc2_bias: new_fc2_bias = old_fc2_bias - mean_diff.
old_fc2_b = W['fc2_b'].copy()
new_fc2_b = old_fc2_b - mean_diff
print("old_fc2_b:", old_fc2_b)
print("new_fc2_b:", new_fc2_b)

# Create candidate with only fc2_bias changed
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'fc2_b':
        candidate[name] = new_fc2_b
    else:
        candidate[name] = W[name].copy()

np.savez('/work/candidate_bias_correct.npz', **candidate)
print("Saved candidate_bias_correct.npz")

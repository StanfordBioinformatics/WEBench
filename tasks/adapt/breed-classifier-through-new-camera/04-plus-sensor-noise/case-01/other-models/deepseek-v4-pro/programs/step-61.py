# WHY: Create a candidate with per-channel variance scaling but no bias change.
import numpy as np

conv1_w_src = W['conv1_w']
conv1_b_src = W['conv1_b']

# Scales from earlier: [16.52029133, 10.01473185, 10.64748604]
scales = np.array([16.52029133, 10.01473185, 10.64748604])
new_conv1_w = conv1_w_src * scales[None, :, None, None]
new_conv1_b = conv1_b_src.copy()

new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        new_weights[name] = new_conv1_w.astype(np.float64)
    elif name == 'conv1_b':
        new_weights[name] = new_conv1_b.astype(np.float64)
    else:
        new_weights[name] = arr.astype(np.float64)

np.savez('/work/answer_scale_nobias.npz', **new_weights)
print("Saved scale_nobias candidate.")

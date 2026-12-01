# WHY: Test a candidate with moderate uniform scaling of conv1 weights.
import numpy as np

conv1_w_src = W['conv1_w']
conv1_b_src = W['conv1_b']
scale = 4.0
new_conv1_w = conv1_w_src * scale
new_conv1_b = conv1_b_src.copy()  # keep original bias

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

np.savez('/work/answer_scale4.npz', **new_weights)
print("Saved scale4 candidate.")

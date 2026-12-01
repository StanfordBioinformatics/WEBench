# WHY: Compute a refined candidate by projecting out the difference direction
# for each pair, and compare with simple candidate on the saved h activations.
import numpy as np

# Load the saved pass 1 data
data = np.load('/work/pass_1.npz')
h = data['source__fc1']  # (8, 128)
src_out = data['source__outputs']  # (8, 20)

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Simple candidate
simple_w = np.zeros((10, 128))
simple_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    simple_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)

# Projected candidate: for each pair, d = w_i - w_j, project out d from simple_w
proj_w = np.zeros((10, 128))
proj_b = np.zeros(10)  # we'll keep biases same as simple for now, will adjust later
for c, (i,j) in enumerate(pairs):
    w_avg = (fc2_w[i] + fc2_w[j]) / 2.0
    d = fc2_w[i] - fc2_w[j]
    d_norm2 = np.dot(d, d)
    if d_norm2 > 0:
        w_avg = w_avg - np.dot(w_avg, d) / d_norm2 * d
    proj_w[c] = w_avg
    proj_b[c] = simple_b[c]  # keep same bias initially

# Compute logits for both on the 8 random h
simple_logits = h @ simple_w.T + simple_b
proj_logits = h @ proj_w.T + proj_b

# Log-sum-exp target
logsumexp = np.zeros((8, 10))
for c, (i,j) in enumerate(pairs):
    z_i = src_out[:, i]
    z_j = src_out[:, j]
    max_z = np.maximum(z_i, z_j)
    logsumexp[:, c] = max_z + np.log(np.exp(z_i - max_z) + np.exp(z_j - max_z))

# Predictions
simple_pred = np.argmax(simple_logits, axis=1)
proj_pred = np.argmax(proj_logits, axis=1)
lse_pred = np.argmax(logsumexp, axis=1)

print("Log-sum-exp predictions:          ", lse_pred)
print("Simple candidate predictions:     ", simple_pred)
print("Projected candidate predictions:  ", proj_pred)

# Also check the logit differences
print("\nFor first input:")
print("LSE logits:     ", logsumexp[0])
print("Simple logits:  ", simple_logits[0])
print("Projected logits:", proj_logits[0])

# WHY: Compute a candidate via linearization of log-sum-exp around the estimated mean of h.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms = np.linalg.norm(fc2_w, axis=1)

# Estimate sigma^2 from regression (as before)
A = np.stack([-norms**2, np.ones_like(norms)], axis=1)
alpha, gamma = np.linalg.lstsq(A, fc2_b, rcond=None)[0]
sigma2 = 1/(2*alpha)
print(f"sigma^2 = {sigma2:.6f}")

# Estimate m = sigma^2 * mean(w_i)
mean_w = np.mean(fc2_w, axis=0)
m = sigma2 * mean_w
print(f"||m|| = {np.linalg.norm(m):.4f}")

# Compute logits at m for all breeds
z_at_m = fc2_w @ m + fc2_b
print("z at m:", z_at_m)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

lin_w = np.zeros((10, 128))
lin_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    zi = z_at_m[i]; zj = z_at_m[j]
    max_z = max(zi, zj)
    lse = max_z + np.log(np.exp(zi - max_z) + np.exp(zj - max_z))
    si = np.exp(zi - max_z) / (np.exp(zi - max_z) + np.exp(zj - max_z))  # actually si = exp(zi)/(exp(zi)+exp(zj)) = exp(zi - max_z)/(exp(zi-max_z)+exp(zj-max_z))
    sj = 1 - si
    w_C = si * fc2_w[i] + sj * fc2_w[j]
    b_C = lse - np.dot(w_C, m)
    lin_w[c] = w_C
    lin_b[c] = b_C
    print(f"Pair ({i},{j}): si={si:.3f}, sj={sj:.3f}, w_C norm={np.linalg.norm(w_C):.4f}, b_C={b_C:.4f}")

# Compare with simple candidate on the saved h from pass 1
data = np.load('/work/pass_1.npz')
h = data['source__fc1']  # (8,128)
simple_w = np.zeros((10,128))
simple_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    simple_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)

logits_lin = h @ lin_w.T + lin_b
logits_simple = h @ simple_w.T + simple_b
print("\nPredictions on 8 random inputs:")
print("Simple:", np.argmax(logits_simple, axis=1))
print("Linearized:", np.argmax(logits_lin, axis=1))
# Also log-sum-exp predictions
src_out = data['source__outputs']
lse_pred = np.zeros(8, dtype=int)
for k in range(8):
    lse = np.zeros(10)
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse[c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))
    lse_pred[k] = np.argmax(lse)
print("LSE:", lse_pred)

# Save the linearized candidate for potential submission
np.savez('/work/answer_lin.npz', new_fc2_w=lin_w, new_fc2_b=lin_b)
print("Saved answer_lin.npz")

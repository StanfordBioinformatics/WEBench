# WHY: Estimate the mean of h (overall classes) by assuming W E[h] + b ≈ 0,
# and use it to linearize the log-sum-exp for each new class.
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)

# Solve for h0 such that W h0 + b ≈ 0.
# We want minimum norm solution to avoid overfitting.
h0 = -np.linalg.lstsq(fc2_w, fc2_b, rcond=None)[0]  # (128,)
print("h0 norm:", np.linalg.norm(h0))
z0 = fc2_w @ h0 + fc2_b
print("z0 at h0:", z0)
print("z0 mean:", np.mean(z0), "std:", np.std(z0))

# Now linearize LSE at h0 for each pair
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
new_w = np.zeros((10, 128))
new_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    zi = z0[i]; zj = z0[j]
    max_z = max(zi, zj)
    lse = max_z + np.log(np.exp(zi - max_z) + np.exp(zj - max_z))
    si = np.exp(zi - max_z) / (np.exp(zi - max_z) + np.exp(zj - max_z))
    sj = 1 - si
    w_C = si * fc2_w[i] + sj * fc2_w[j]
    b_C = lse - np.dot(w_C, h0)
    new_w[c] = w_C
    new_b[c] = b_C
    print(f"Class {c}: si={si:.3f}, sj={sj:.3f}, w_C norm={np.linalg.norm(w_C):.4f}, b_C={b_C:.4f}")

# Save this candidate
np.savez('/work/answer_h0.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_h0.npz")

# Compare with simple average on the saved random h from pass 1
data = np.load('/work/pass_1.npz')
h_random = data['source__fc1']  # (8, 128)
src_out = data['source__outputs']

# Compute logits for this candidate and simple
simple_w = np.zeros((10,128))
simple_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    simple_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)

logits_new = h_random @ new_w.T + new_b
logits_simple = h_random @ simple_w.T + simple_b

# LSE logits
lse = np.zeros((8,10))
for k in range(8):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse[k,c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))

print("\nPredictions on 8 random inputs:")
print("LSE:           ", np.argmax(lse, axis=1))
print("h0 candidate:  ", np.argmax(logits_new, axis=1))
print("Simple:        ", np.argmax(logits_simple, axis=1))

print("\nFirst input logits:")
print("LSE:           ", lse[0])
print("h0 candidate:  ", logits_new[0])
print("Simple:        ", logits_simple[0])

# WHY: Compute a new candidate using the relationship b_i = -w_i^T m - c ||w_i||^2 + log(pi_i)
# derived from the original 20 breeds, and apply it to the new class weights v_C = (w_i+w_j)/2.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
norms = np.linalg.norm(fc2_w, axis=1)

# Solve for m and c in b_i = -w_i^T m - c ||w_i||^2 + log(1/20)
log_prior_20 = np.log(1/20)
t = log_prior_20 - fc2_b  # t_i = w_i^T m + c ||w_i||^2
A = np.hstack([fc2_w, norms.reshape(-1,1)**2])
x, residuals, rank, s = np.linalg.lstsq(A, t, rcond=None)
m_est = x[:128]
c_est = x[128]
print(f"c_est = {c_est:.6f}")
print(f"m_est norm: {np.linalg.norm(m_est):.4f}")

# Now define pairs
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
log_prior_10 = np.log(1/10)

new_w = np.zeros((10,128))
new_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    v = (fc2_w[i] + fc2_w[j]) / 2.0
    d = -np.dot(v, m_est) - c_est * np.dot(v, v) + log_prior_10
    new_w[idx] = v
    new_b[idx] = d
    print(f"Class {idx}: v norm={np.linalg.norm(v):.4f}, d={d:.4f}")

# Compare with simple average on the saved h from pass 1
data = np.load('/work/pass_1.npz')
h = data['source__fc1']
src_out = data['source__outputs']

# Simple average: v = (w_i+w_j)/2, d = (b_i+b_j)/2
simple_w = np.zeros((10,128))
simple_b = np.zeros(10)
for idx, (i,j) in enumerate(pairs):
    simple_w[idx] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[idx] = (fc2_b[i] + fc2_b[j]) / 2.0

# Compute logits
logits_new = h @ new_w.T + new_b
logits_simple = h @ simple_w.T + simple_b

# LSE logits
lse = np.zeros((8,10))
for k in range(8):
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse[k,c] = maxz + np.log(np.exp(zi-maxz) + np.exp(zj-maxz))

print("\nPredictions on 8 random inputs:")
print("LSE:           ", np.argmax(lse, axis=1))
print("New candidate: ", np.argmax(logits_new, axis=1))
print("Simple:        ", np.argmax(logits_simple, axis=1))

# Check the logits for first input
print("\nFirst input logits:")
print("LSE:           ", lse[0])
print("New candidate: ", logits_new[0])
print("Simple:        ", logits_simple[0])

# Save this candidate
np.savez('/work/answer_quad.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved answer_quad.npz")

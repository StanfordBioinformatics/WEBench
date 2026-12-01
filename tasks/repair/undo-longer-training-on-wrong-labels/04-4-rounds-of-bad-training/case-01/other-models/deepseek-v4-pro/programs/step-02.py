# WHY: Inspect the faulty head weights and mislabel matrix to understand the damage.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
M = W['mislabel_matrix']

print("fc1_w shape:", fc1_w.shape)
print("fc1_b shape:", fc1_b.shape)
print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)
print("M:\n", M)

true_to_noisy = np.argmax(M, axis=1)
print("True -> Noisy:", true_to_noisy)
unaffected = np.where(true_to_noisy == np.arange(12))[0]
print("Unaffected:", unaffected)

print("fc1_w norm:", np.linalg.norm(fc1_w))
print("fc1_b norm:", np.linalg.norm(fc1_b))
print("fc2_w norm:", np.linalg.norm(fc2_w))
print("fc2_b norm:", np.linalg.norm(fc2_b))

row_norms = np.linalg.norm(fc2_w, axis=1)
print("fc2_w row norms:", row_norms)

normed = fc2_w / (row_norms[:, None] + 1e-10)
sim = normed @ normed.T
print("fc2_w row cosine similarities:\n", sim)

U, s, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("fc2_w singular values:", s)

U1_s, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
print("fc1_w singular values (first 20):", s1[:20])

attn_q = W['attn_q']
print("attn_q shape:", attn_q.shape)
print("attn_q norm:", np.linalg.norm(attn_q))

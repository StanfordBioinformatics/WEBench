# WHY: Analyze the original fc2 weights and biases, and the redirect mapping
import numpy as np

fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)  # (10, 2)

print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)
print("redirect pairs:")
for i in range(redirect.shape[0]):
    src = redirect[i, 0]
    tgt = redirect[i, 1]
    print(f"  {src} -> {tgt}")

# Norms and biases
norms = np.linalg.norm(fc2_w, axis=1)
print("\nNorms of fc2_w rows:")
for i in range(20):
    print(f"  {i}: norm={norms[i]:.4f}, bias={fc2_b[i]:.4f}")

# Cosine similarity between pairs
print("\nCosine similarities for redirect pairs:")
for i in range(redirect.shape[0]):
    src = redirect[i, 0]
    tgt = redirect[i, 1]
    w_src = fc2_w[src]
    w_tgt = fc2_w[tgt]
    cos_sim = np.dot(w_src, w_tgt) / (np.linalg.norm(w_src) * np.linalg.norm(w_tgt))
    print(f"  {src} -> {tgt}: cos={cos_sim:.4f}")

# Also check correlation between norm and bias
print("\nCorrelation between norm and bias:")
print("  Pearson r:", np.corrcoef(norms, fc2_b)[0,1])

# Let's also see the bias distribution
print("\nBias stats: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}".format(
    np.mean(fc2_b), np.std(fc2_b), np.min(fc2_b), np.max(fc2_b)))

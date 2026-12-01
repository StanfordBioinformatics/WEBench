# WHY: Inspect fc2 weights and biases, and test isotropic Gaussian assumption.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)

print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)

# Compute norms and -0.5 * norm^2
norms = np.linalg.norm(fc2_w, axis=1)
neg_half_norm2 = -0.5 * norms**2
print("norms:", norms)
print("-0.5*norm^2:", neg_half_norm2)
print("fc2_b:", fc2_b)
# check if fc2_b is roughly neg_half_norm2 + constant
diff = fc2_b - neg_half_norm2
print("fc2_b - (-0.5*norm^2):", diff)
print("mean diff:", np.mean(diff))
print("std diff:", np.std(diff))

# Pairwise cosine similarities
normed = fc2_w / (norms[:, None] + 1e-10)
cos = normed @ normed.T
print("cosine similarities:\n", np.round(cos, 2))

# redirect pairs
redirect = W['redirect']
print("\nredirect pairs:")
for s, t in redirect:
    print(f"{s}->{t}: norm s={norms[s]:.4f}, norm t={norms[t]:.4f}, cos={cos[s,t]:.4f}")

# WHY: Inspect fc2 weights and redirect pairs (fixed indexing).
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect']  # (10,2)

print("redirect dtype:", redirect.dtype)
print("redirect:\n", redirect)
# convert to int
redirect = redirect.astype(int)
print("redirect int:\n", redirect)

norms = np.linalg.norm(fc2_w, axis=1)
normed = fc2_w / (norms[:, None] + 1e-10)
cos = normed @ normed.T

print("\nRedirect pairs analysis:")
for s, t in redirect:
    print(f"{s:2d} -> {t:2d}: norm src={norms[s]:.4f}, norm tgt={norms[t]:.4f}, cos={cos[s,t]:.4f}, bias src={fc2_b[s]:.4f}, bias tgt={fc2_b[t]:.4f}")

# Also check singular values of fc2_w
U, S, Vt = np.linalg.svd(fc2_w, full_matrices=False)
print("\nfc2_w singular values:", S)

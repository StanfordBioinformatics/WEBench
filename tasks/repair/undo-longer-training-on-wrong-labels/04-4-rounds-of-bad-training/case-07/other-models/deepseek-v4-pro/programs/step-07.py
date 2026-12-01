# WHY: project fc2_w rows onto attn_q direction
import numpy as np

fc2_w = W['fc2_w']
attn_q = W['attn_q']
proj = fc2_w @ attn_q
print("Projection of fc2_w rows onto attn_q:")
for i, p in enumerate(proj):
    print(f"  Class {i}: {p:.4f}")

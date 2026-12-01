# WHY: Test sum conservation hypothesis: if u_a = -v_a, then u_tgt = S_A + v_src_sum.
import numpy as np

W2 = W['fc2_w']

# Group A
v2 = W2[2]
v3 = W2[3]
v8 = W2[8]
v10 = W2[10]
S_A = v2 + v3 + v8 + v10
print("S_A norm:", np.linalg.norm(S_A))

u2_est = -v2
u8_est = -v8
u10_est = -v10
u3_est = S_A - (u2_est + u8_est + u10_est)  # = v3 + 2*(v2+v8+v10)
print("u3_est norm:", np.linalg.norm(u3_est))

# Alternative: assume u_a are scaled to target_norm, and sum is conserved.
target_norm = 0.91956465
# Directions of u_a from flipped faulty
e2 = -v2 / np.linalg.norm(v2)
e8 = -v8 / np.linalg.norm(v8)
e10 = -v10 / np.linalg.norm(v10)
# We want n2*e2 + n8*e8 + n10*e10 + u3 = S_A, with u3 orthogonal to e2,e8,e10.
# Project S_A onto the span of e2,e8,e10 and onto orthogonal complement.
# Stack e2,e8,e10 as columns of E (128x3)
E = np.column_stack([e2, e8, e10])
# Projection matrix P = E @ E^T (since E columns are orthonormal? They are not necessarily orthogonal.)
# Instead, use least squares to find coefficients c such that E @ c approximates S_A, then u3 = S_A - E @ c.
c, residuals, rank, s = np.linalg.lstsq(E, S_A, rcond=None)
proj = E @ c
u3_orth = S_A - proj
print("Coefficients c:", c)
print("Norms of u_src if set to c_i * e_i: ", np.abs(c))
print("u3_orth norm:", np.linalg.norm(u3_orth))
print("Are e_i orthogonal?")
print("dot(e2,e8):", np.dot(e2, e8))
print("dot(e2,e10):", np.dot(e2, e10))
print("dot(e8,e10):", np.dot(e8, e10))

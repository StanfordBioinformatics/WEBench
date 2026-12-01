# WHY: Compute expected logit matrix E[i,j] = w_j · w_i + b_j (assuming mu_i = w_i).
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
redirect = W['redirect'].astype(int)

# E[i,j] = dot(w_j, w_i) + b_j
# This is (20,20): rows are true class i, columns are classifier j.
E = fc2_w @ fc2_w.T + fc2_b[None, :]  # (20,20): E[i,j] = w_j·w_i + b_j
# Actually we need to be careful: fc2_w @ fc2_w.T gives matrix where (i,j) is w_i·w_j.
# So E[i,j] = w_j·w_i + b_j = (fc2_w @ fc2_w.T)[i,j] + b_j
E = fc2_w @ fc2_w.T + fc2_b[None, :]

print("E matrix (expected logits) shape:", E.shape)
print("Diagonal (self-logit):")
for i in range(20):
    print(f"  {i}: {E[i,i]:.4f}")
print("\nOff-diagonal: for each row i, the max non-diagonal logit and which j:")
for i in range(20):
    off_diag = E[i, :].copy()
    off_diag[i] = -np.inf
    max_j = np.argmax(off_diag)
    print(f"  {i}: max off-diag = {E[i,max_j]:.4f} at j={max_j}, margin = {E[i,i] - E[i,max_j]:.4f}")
print("\nFor each redirect pair (s,t):")
for s, t in redirect:
    print(f"  {s}->{t}: E[s,s]={E[s,s]:.4f}, E[s,t]={E[s,t]:.4f}, E[t,t]={E[t,t]:.4f}, E[t,s]={E[t,s]:.4f}")
    # also check max other for s and t
    off_s = E[s,:].copy(); off_s[s] = -np.inf; off_s[t] = -np.inf
    max_s_other = np.max(off_s)
    off_t = E[t,:].copy(); off_t[t] = -np.inf; off_t[s] = -np.inf
    max_t_other = np.max(off_t)
    print(f"    s max other: {max_s_other:.4f}, t max other: {max_t_other:.4f}")

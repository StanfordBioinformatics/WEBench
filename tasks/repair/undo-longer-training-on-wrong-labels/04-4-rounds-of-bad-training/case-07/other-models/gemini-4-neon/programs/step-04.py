# WHY: Investigate what distinguishes hidden units like 122 and 63 in fc1_w, fc1_b, and fc2_w, and analyze the singular value / subspace structure of fc1_w and fc2_w.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]

# 1. Check correlation between fc2_w[S_all] mean and fc2_w[U_all] / fc2_w[A_all] / fc1_w properties
m_S = fc2_w[S_all].mean(axis=0)
m_U = fc2_w[U_all].mean(axis=0)
m_A = fc2_w[A_all].mean(axis=0)
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)

# Look at fc1_w row projections onto top singular vectors of fc1_w, and onto conv6_b, attn_q, positive part of conv6_b
U1, s1, Vt1 = np.linalg.svd(fc1_w)
print("Top 15 singular values of fc1_w:", np.round(s1[:15], 4))
# Correlate each left singular vector U1[:, k] with m_S, m_Sc, m_Sd, m_U, fc2_w[3], fc2_w[9]
print("\nCorrelations of fc1_w left singular vectors U1[:, k] (k=0..15) with fc2_w patterns:")
print("  k  s1[k] |   m_S   m_Sc   m_Sd    m_U  fc2[3] fc2[9] | fc1_b  fc1_rm")
for k in range(16):
    u = U1[:, k]
    c_mS = np.corrcoef(u, m_S)[0,1]
    c_Sc = np.corrcoef(u, m_Sc)[0,1]
    c_Sd = np.corrcoef(u, m_Sd)[0,1]
    c_U  = np.corrcoef(u, m_U)[0,1]
    c_3  = np.corrcoef(u, fc2_w[3])[0,1]
    c_9  = np.corrcoef(u, fc2_w[9])[0,1]
    c_b  = np.corrcoef(u, fc1_b)[0,1]
    c_rm = np.corrcoef(u, fc1_w.mean(axis=1))[0,1]
    print(f"{k:3d} {s1[k]:6.3f} | {c_mS:+6.3f} {c_Sc:+6.3f} {c_Sd:+6.3f} {c_U:+6.3f} {c_3:+6.3f} {c_9:+6.3f} | {c_b:+6.3f} {c_rm:+6.3f}")

# 2. Check alignment of fc1_w rows with conv6_b (since g = sum_p a_p relu(conv6_w * f5 + conv6_b) >= 0)
g_proxy_ones = np.ones(128)
g_proxy_relu_b6 = np.maximum(conv6_b, 0)
g_proxy_attn = attn_q

for name, v in [("ones", g_proxy_ones), ("relu(conv6_b)", g_proxy_relu_b6), ("conv6_b", conv6_b), ("attn_q", g_proxy_attn), ("conv6_w_norm", np.linalg.norm(conv6_w.reshape(128,-1), axis=1))]:
    proj = fc1_w @ v
    print(f"\nfc1_w @ {name:14s}: corr with m_S={np.corrcoef(proj, m_S)[0,1]:+.3f}, m_Sc={np.corrcoef(proj, m_Sc)[0,1]:+.3f}, m_Sd={np.corrcoef(proj, m_Sd)[0,1]:+.3f}, m_U={np.corrcoef(proj, m_U)[0,1]:+.3f}, fc2[3]={np.corrcoef(proj, fc2_w[3])[0,1]:+.3f}, fc2[9]={np.corrcoef(proj, fc2_w[9])[0,1]:+.3f}")
    print(f"   val for j=122: {proj[122]:+.4f} (rank {np.sum(proj > proj[122])}/128), j=63: {proj[63]:+.4f} (rank {np.sum(proj > proj[63])}/128)")

# 3. Check fc1_w @ v + fc1_b quantiles vs j=122, 63, 112, 2
# Wait: DO NOT evaluate ReLU on inputs! Just check linear dot products of weight vectors (allowed by Rule 1)
print("\nStats of fc1_w[122] and fc1_w[63] vs other rows:")
for j in [122, 63, 112, 2, 8, 1, 15, 109]:
    row = fc1_w[j]
    # correlation with mean fc1_w row, and dot with fc2_w[:, j]
    print(f"j={j:3d}: fc1_w mean={row.mean():+.4f} std={row.std():.4f} min={row.min():+.3f} max={row.max():+.3f} frac_pos={(row>0).mean():.3f} | dot(row, relu(conv6_b))={row @ g_proxy_relu_b6:+.3f} | fc1_b={fc1_b[j]:+.4f}")

# 4. Check pairwise correlation of fc2_w rows in DIFFERENT subspaces (after removing u0!)
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
print("\nV2[0] (top right singular vector of fc2_w, length 128):")
v0 = Vt2[0]
# flip sign so u0 is mostly positive on S_all
if U2[S_all, 0].mean() < 0:
    u0 = -U2[:, 0]
    v0 = -Vt2[0]
else:
    u0 = U2[:, 0]
    v0 = Vt2[0]
print("u0 * s0 (per class in [0,5,6,9, 4,8,11,3, 1,2,7,10]):")
for c in [0,5,6,9, 4,8,11,3, 1,2,7,10]:
    print(f"  cls {c:2d}: {u0[c]*s2[0]:+.4f}")
print("v0 stats: min=%.4f max=%.4f mean=%.4f frac_neg=%.3f frac_pos=%.3f" % (v0.min(), v0.max(), v0.mean(), (v0<0).mean(), (v0>0).mean()))
print("Top 15 most negative entries of v0 (j, v0[j], m_S[j], m_U[j]):")
for j in np.argsort(v0)[:15]:
    print(f"  j={j:3d}: v0={v0[j]:+.4f}, m_S={m_S[j]:+.4f}, m_U={m_U[j]:+.4f}, fc2[3]={fc2_w[3,j]:+.4f}, fc2[9]={fc2_w[9,j]:+.4f}")

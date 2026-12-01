# WHY: Compare the healthy trunk's conv6_w output singular subspace with fc1_w and fc2_w @ fc1_w to detect any directions in g-space that fc1_w attenuated or shifted during fine-tuning.
import numpy as np

conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_b = W['conv6_b']
attn_q  = W['attn_q']
fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']

cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

c6_flat = conv6_w.reshape(128, -1)
Uc6, sc6, _ = np.linalg.svd(c6_flat, full_matrices=False)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
M = fc2_w @ fc1_w

print("=== Each conv6_w left singular vector Uc6[:, k] mapped through fc1_w and M = fc2_w @ fc1_w ===")
print("  k  sc6[k] | ||fc1 u|| ||M u|| ||Vt1[:9] u|| | M[cls_ord] @ u:  0:Bi  5:Pe  6:Ra | 9:Si |  4:Ha  8:Sa  11:W | 3:GP |  1:Bo  2:BS  7:RB  10:S")
for k in range(18):
    u = Uc6[:, k]
    n_fc1 = np.linalg.norm(fc1_w @ u)
    mu = M @ u
    n_M = np.linalg.norm(mu)
    al9 = np.linalg.norm(Vt1[:9] @ u)
    r = mu[cls_ord]
    print(f"{k:3d} {sc6[k]:6.3f} |   {n_fc1:6.3f}  {n_M:6.3f}     {al9:5.3f}     | {r[0]:+5.2f} {r[1]:+5.2f} {r[2]:+5.2f} |{r[3]:+5.2f} | {r[4]:+5.2f} {r[5]:+5.2f} {r[6]:+5.2f} |{r[7]:+5.2f} | {r[8]:+5.2f} {r[9]:+5.2f} {r[10]:+5.2f} {r[11]:+5.2f}")

# Principal angles between Uc6[:, :k] and Vt1[:k].T for k=8..14
print("\n=== Principal cosines between Uc6[:, :k] and Vt1[:k].T ===")
for k in [8, 9, 10, 11, 12]:
    cosines = np.linalg.svd(Uc6[:, :k].T @ Vt1[:k].T, compute_uv=False)
    print(f"k={k:2d}: {np.round(cosines, 3)}")

# Check singular values of fc1_w restricted to Uc6[:, :12] and to Uc6[:, 12:]!
print("\n=== Singular values of fc1_w @ Uc6[:, :12] (128x12) vs fc1_w @ Uc6[:, 12:] (128x116) ===")
s_in  = np.linalg.svd(fc1_w @ Uc6[:, :12], compute_uv=False)
s_out = np.linalg.svd(fc1_w @ Uc6[:, 12:], compute_uv=False)
print("in  Uc6[:, :12] (12 vals):", np.round(s_in, 4))
print("out Uc6[:, 12:] (top 15) :", np.round(s_out[:15], 4))

# Also check singular values of M @ Uc6[:, :12] vs M @ Uc6[:, 12:]
sm_in  = np.linalg.svd(M @ Uc6[:, :12], compute_uv=False)
sm_out = np.linalg.svd(M @ Uc6[:, 12:], compute_uv=False)
print("M in  Uc6[:, :12]:", np.round(sm_in, 4))
print("M out Uc6[:, 12:]:", np.round(sm_out, 4))

# Check what Uc6[:, :12] directions have SMALL ||fc1_w @ u|| (SVD of fc1_w @ Uc6[:, :12]!)
U_in, S_in, Vt_in = np.linalg.svd(fc1_w @ Uc6[:, :12], full_matrices=False)
print("\n=== Directions inside span(Uc6[:, :12]) sorted by ||fc1_w @ d|| (smallest to largest) ===")
for i in range(11, -1, -1):
    d = Uc6[:, :12] @ Vt_in[i]  # unit vector in R^128 (g-space)
    m_d = M @ d
    r = m_d[cls_ord]
    c_b = d @ conv6_b / np.linalg.norm(conv6_b)
    c_q = d @ attn_q / np.linalg.norm(attn_q)
    c_1 = d.sum() / np.sqrt(128)
    print(f"idx={i:2d} s_fc1={S_in[i]:.3f} ||M d||={np.linalg.norm(m_d):.3f} | c6_b:{c_b:+.2f} q:{c_q:+.2f} 1:{c_1:+.2f} | "
          f"{r[0]:+5.2f} {r[1]:+5.2f} {r[2]:+5.2f} |{r[3]:+5.2f} | {r[4]:+5.2f} {r[5]:+5.2f} {r[6]:+5.2f} |{r[7]:+5.2f} | {r[8]:+5.2f} {r[9]:+5.2f} {r[10]:+5.2f} {r[11]:+5.2f}")

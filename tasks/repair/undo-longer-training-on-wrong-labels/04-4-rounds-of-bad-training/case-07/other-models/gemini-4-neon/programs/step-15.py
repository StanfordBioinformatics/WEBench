# WHY: Test whether fc1_w was shifted during the fine-tune by checking its component orthogonal to Uc6[:, :12], and analyze the full 128D structure of fc2_w's damage (both signal and bulk components).
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)
P_c6_sig  = Uc6[:, :12] @ Uc6[:, :12].T
P_c6_perp = np.eye(128) - P_c6_sig

# Decompose fc1_w into g-signal part and g-perp part
W1_g_sig  = fc1_w @ P_c6_sig
W1_g_perp = fc1_w @ P_c6_perp

# Check ones vector decomposed into Uc6[:12] vs perp
ones = np.ones(128)
ones_sig  = P_c6_sig @ ones
ones_perp = P_c6_perp @ ones
print(f"||ones_sig||={np.linalg.norm(ones_sig):.3f}, ||ones_perp||={np.linalg.norm(ones_perp):.3f} (total={np.linalg.norm(ones):.3f})")

# Compute projections of fc1_w rows onto ones_sig, ones_perp, relu(conv6_b)_sig, relu(conv6_b)_perp
rb = np.maximum(conv6_b, 0)
rb_sig  = P_c6_sig @ rb
rb_perp = P_c6_perp @ rb
print(f"||rb_sig||={np.linalg.norm(rb_sig):.3f}, ||rb_perp||={np.linalg.norm(rb_perp):.3f} (total={np.linalg.norm(rb):.3f})")

fc1_ones_sig  = fc1_w @ ones_sig
fc1_ones_perp = fc1_w @ ones_perp
fc1_rb_sig    = fc1_w @ rb_sig
fc1_rb_perp   = fc1_w @ rb_perp

# Check correlations with ALL 12 classes of fc2_w and key contrasts!
d_cat = fc2_w[9] - fc2_w[S_cat].mean(0)
d_dog = fc2_w[3] - fc2_w[S_dog].mean(0)
m_S   = fc2_w[S_all].mean(0)
m_U   = fc2_w[U_all].mean(0)
m_A   = fc2_w[A_all].mean(0)
d_AS  = m_A - m_S
d_US  = m_U - m_S
d_AU  = m_A - m_U

print("\nCorrelations of fc1_w row projections (g_sig vs g_perp) with fc2_w vectors:")
print("  vec           |  ones_sig  ones_perp |   rb_sig   rb_perp |    fc1_b")
for name, v in [("d_cat", d_cat), ("d_dog", d_dog), ("d_AS", d_AS), ("d_US", d_US), ("d_AU", d_AU), ("m_S", m_S), ("m_A", m_A), ("m_U", m_U)]:
    print(f"  {name:13s} |  {np.corrcoef(v, fc1_ones_sig)[0,1]:+8.3f}  {np.corrcoef(v, fc1_ones_perp)[0,1]:+9.3f} | "
          f"{np.corrcoef(v, fc1_rb_sig)[0,1]:+8.3f}  {np.corrcoef(v, fc1_rb_perp)[0,1]:+8.3f} | {np.corrcoef(v, fc1_b)[0,1]:+8.3f}")

print("\nPer-class correlation of fc2_w[c] with fc1_ones_sig, fc1_ones_perp, fc1_rb_perp, fc1_b:")
for c, n in zip(cls_ord, names_ord):
    v = fc2_w[c]
    print(f"  {n:>4s} | ones_sig={np.corrcoef(v, fc1_ones_sig)[0,1]:+.3f} ones_perp={np.corrcoef(v, fc1_ones_perp)[0,1]:+.3f} "
          f"rb_perp={np.corrcoef(v, fc1_rb_perp)[0,1]:+.3f} fc1_b={np.corrcoef(v, fc1_b)[0,1]:+.3f}")

# Check ALSO: what is the vector in g-space M_c = fc2_w[c] @ fc1_w decomposed into g_sig vs g_perp?!
M_sig  = fc2_w @ W1_g_sig
M_perp = fc2_w @ W1_g_perp
print("\nCompare M = fc2_w @ fc1_w in Uc6[:12] (g_sig) vs Uc6[12:] (g_perp):")
print(" cls | ||M_sig|| mean(M_sig) | ||M_perp|| mean(M_perp) | cos(M_perp, ones_perp) | cos(M_perp, rb_perp)")
for c, n in zip(cls_ord, names_ord):
    ms = M_sig[c]; mp = M_perp[c]
    c1 = mp @ ones_perp / (np.linalg.norm(mp) * np.linalg.norm(ones_perp))
    cr = mp @ rb_perp / (np.linalg.norm(mp) * np.linalg.norm(rb_perp))
    print(f"  {n:>4s} |   {np.linalg.norm(ms):.4f}    {ms.mean():+7.4f}  |    {np.linalg.norm(mp):.4f}     {mp.mean():+7.4f}  |         {c1:+6.3f}         |        {cr:+6.3f}")

# Check SVD of M_perp!
Ump, smp, Vtmp = np.linalg.svd(M_perp[cls_ord], full_matrices=False)
print("\nSingular values of M_perp:", np.round(smp, 4))
print("Top 3 left singular vectors of M_perp (ordered S_cat|A_cat|S_dog|A_dog|U):")
for k in range(3):
    v = Vtmp[k]
    c1 = v @ ones_perp / np.linalg.norm(ones_perp)
    cr = v @ rb_perp / np.linalg.norm(rb_perp)
    print(f"  u{k} (s={smp[k]:.3f}, cos_1p={c1:+.3f}, cos_rbp={cr:+.3f}): " + " ".join(f"{Ump[i,k]:+5.2f}" for i in range(12)))

# Also check SVD of fc1_w @ P_c6_perp, and check if fc1_w has any row mean anomaly!
print("\nfc1_ones_perp stats: mean=%.4f std=%.4f min=%.4f max=%.4f" % (fc1_ones_perp.mean(), fc1_ones_perp.std(), fc1_ones_perp.min(), fc1_ones_perp.max()))
print("fc1_ones_sig  stats: mean=%.4f std=%.4f min=%.4f max=%.4f" % (fc1_ones_sig.mean(), fc1_ones_sig.std(), fc1_ones_sig.min(), fc1_ones_sig.max()))

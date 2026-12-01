# WHY: Test for group-specific (Cat-only vs Dog-only) shifts in fc2_w across hidden units stratified by fc1_w@mg_cat and fc1_w@mg_dog, check uncontaminated breed contrasts, and test fc1_w for fine-tuning distortion.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# Clean UNCONTAMINATED group-mean directions in g-space (using W2_sig @ fc1_w, zero bulk!)
M_sig = W2_sig @ fc1_w
mg_cat = unit(M_sig[G_cat].mean(0))
mg_dog = unit(M_sig[G_dog].mean(0))
mg_U   = unit(M_sig[U_all].mean(0))
mg_1   = unit(np.ones(128))

# Stratify the 128 hidden units j by their linear alignment with mg_cat, mg_dog, mg_U, and ones!
a_cat = fc1_w @ mg_cat
a_dog = fc1_w @ mg_dog
a_U   = fc1_w @ mg_U
a_1   = fc1_w @ mg_1

# Compute raw fc2_w averages on 4 quadrants of (a_cat, a_dog) AND on high/low a_1!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
m_Sc  = fc2_w[S_cat].mean(0)
m_Sd  = fc2_w[S_dog].mean(0)
m_U   = fc2_w[U_all].mean(0)

print("=== Stratifying all 128 hidden units by (fc1_w@mg_cat, fc1_w@mg_dog) sign ===")
quads = [
    ("Cat+ Dog- (Cat-only)", (a_cat > 0.05) & (a_dog < -0.05)),
    ("Cat- Dog+ (Dog-only)", (a_cat < -0.05) & (a_dog > 0.05)),
    ("Cat+ Dog+ (Both+)",    (a_cat > 0.05) & (a_dog > 0.05)),
    ("Cat- Dog- (Neither)",  (a_cat < -0.05) & (a_dog < -0.05)),
    ("High fc1@1 (>+0.05)",  (a_1 > 0.05)),
    ("Low  fc1@1 (<-0.05)",  (a_1 < -0.05)),
    ("U-only (a_U>+0.1, C/D<0)", (a_U > 0.1) & (a_cat < 0) & (a_dog < 0)),
]
print("quadrant                 |  N |  m_Sc   9:Si (9-Sc) |  m_Sd   3:GP (3-Sd) |   m_U | mean(fc1_b) mean(fc1@1)")
for qname, mask in quads:
    n = mask.sum()
    if n == 0: continue
    print(f"{qname:24s} | {n:2d} | {m_Sc[mask].mean():+6.3f} {fc2_w[9,mask].mean():+6.3f} ({d_9Sc[mask].mean():+5.3f}) | "
          f"{m_Sd[mask].mean():+6.3f} {fc2_w[3,mask].mean():+6.3f} ({d_3Sd[mask].mean():+5.3f}) | "
          f"{m_U[mask].mean():+6.3f} |    {fc1_b[mask].mean():+6.3f}      {a_1[mask].mean():+6.3f}")

# Now do the SAME stratification using ONLY the BULK part W2_blk (no breed-discriminative W2_sig!)
print("\n=== SAME stratification on BULK W2_blk ONLY (zero W2_sig breed contrast!) ===")
m_Sc_b = W2_blk[S_cat].mean(0)
m_Sd_b = W2_blk[S_dog].mean(0)
m_U_b  = W2_blk[U_all].mean(0)
d_9Sc_b = W2_blk[9] - m_Sc_b
d_3Sd_b = W2_blk[3] - m_Sd_b
for qname, mask in quads:
    n = mask.sum()
    if n == 0: continue
    print(f"{qname:24s} | {n:2d} | {m_Sc_b[mask].mean():+6.3f} {W2_blk[9,mask].mean():+6.3f} ({d_9Sc_b[mask].mean():+5.3f}) | "
          f"{m_Sd_b[mask].mean():+6.3f} {W2_blk[3,mask].mean():+6.3f} ({d_3Sd_b[mask].mean():+5.3f}) | "
          f"{m_U_b[mask].mean():+6.3f}")

# Check UNCONTAMINATED C2-style weights: compare 9:Si and 3:GP without h_AS self-correlation!
# Build h_blk_S = unit(-W2_blk[S_all].mean(0)) (ZERO dependence on 9:Si, 3:GP, or U!)
# Wait: also compare with h_blk (SVD of W2_blk) and h_blk_US = unit(W2_blk[U_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_S = unit(-W2_blk[S_all].mean(0))
h_sig_1 = unit(P_sig @ (fc1_w @ np.ones(128)))
# Test how well 9:Si and 3:GP retain their breed-specific weights in C2 (which uses h_blk + h_sig_1, NOT h_AS)!
c2 = np.load('/work/cand_c2.npz')
W2_c2 = fc2_w + c2['U2'] @ c2['V2'][:, :128]
M_c2 = W2_c2 @ fc1_w
print("\n=== Check within-group distinctness in C2 (uncontaminated by h_AS!) vs C3 ===")
for label, Wm in [("raw", fc2_w), ("C2(blk+s1)", W2_c2)]:
    Mm = Wm @ fc1_w
    print(f"\nModel {label}:")
    for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
        for c in grp:
            oth = [x for x in grp if x != c]
            wd = Wm[c] - Wm[oth].mean(0)
            md = unit(Mm[c] - Mm[oth].mean(0))
            zd = fc1_w @ md
            top15_w = np.sort(Wm[c])[-15:].mean()
            print(f"  {name_map[c]:>4s}: ||wd||={np.linalg.norm(wd):.3f}  corr(zd, wd)={np.corrcoef(zd, wd)[0,1]:+.3f}  top15(W[c])={top15_w:+.4f}")

# Check fc1_w entry distribution (is bulk still near-uniform init? what is the Frobenius norm of fc1_w vs init?)
fc1_blk = (U1[:, 9:] * s1[9:]) @ Vt1[9:, :]
print("\nfc1_w bulk (k>=9) stats: std=%.5f (PyTorch Linear(128,128) init std=%.5f), kurtosis check: mean(x^4)/mean(x^2)^2=%.3f (uniform=1.8, normal=3.0)" % (
    fc1_blk.std(), 1/np.sqrt(3*128), np.mean(fc1_blk**4)/(np.mean(fc1_blk**2)**2)
))
print("fc1_w full stats:        std=%.5f, kurtosis=%.3f" % (
    fc1_w.std(), np.mean(fc1_w**4)/(np.mean(fc1_w**2)**2)
))

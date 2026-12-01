# WHY: Test for fine-tuning damage in fc1_w and fc1_b by comparing hidden units selective for suppressed, absorbing, and unaffected breeds, and inspect the exact structure of fc2_w and fc1_w.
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

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig

# Remove vb0 using U_all linear law ONLY for identifying which neurons favor which breed
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
slope, intercept = np.linalg.lstsq(np.vstack([sig_norm[U_all], np.ones(4)]).T, proj_vb0[U_all], rcond=None)[0]
W2_bal = fc2_w - np.outer(proj_vb0 - (slope * sig_norm + intercept), vb0)

# 1. For each breed c, find top-10 hidden units with highest W2_bal[c, j] (and also highest W2_sig[c, j])
# Check their fc1_row_norm, fc1_sig_norm, fc1_row_mean, fc1_b, and mean W2_bal[c, j]!
fc1_rn = np.linalg.norm(fc1_w, axis=1)
fc1_rm = fc1_w.mean(axis=1)
fc1_sn = np.linalg.norm((U1[:, :9] * s1[:9]) @ Vt1[:9, :], axis=1)

print("=== Top-10 most positive hidden units per breed (ranked by W2_bal[c, j]) ===")
print(" cls |  fc1_rn  fc1_sn  fc1_rm   fc1_b | raw_w2  bal_w2  sig_w2 | top_j_raw_w2[c] - raw_w2[target]")
for c, n in zip(cls_ord, names_ord):
    top = np.argsort(W2_bal[c])[::-1][:12]
    tgt = 9 if c in S_cat else (3 if c in S_dog else c)
    diff_tgt = (fc2_w[c, top] - fc2_w[tgt, top]).mean() if c in S_all else 0.0
    print(f"{n:>4s} |  {fc1_rn[top].mean():.4f}  {fc1_sn[top].mean():.4f} {fc1_rm[top].mean():+7.4f} {fc1_b[top].mean():+7.4f} | "
          f"{fc2_w[c,top].mean():+6.3f}  {W2_bal[c,top].mean():+6.3f}  {W2_sig[c,top].mean():+6.3f} | {diff_tgt:+6.3f}")

# 2. Check within-group selective neurons!
# In cat group: neurons with high (W2_bal[s] - W2_bal[9]) vs high (W2_bal[9] - mean(W2_bal[S_cat]))
# In dog group: neurons with high (W2_bal[s] - W2_bal[3]) vs high (W2_bal[3] - mean(W2_bal[S_dog]))
print("\n=== Neurons selective for within-group contrasts (top 15 positive vs top 15 negative) ===")
contrasts_h = [
    ("9:Si vs S_cat (bal)", W2_bal[9] - W2_bal[S_cat].mean(0)),
    ("3:GP vs S_dog (bal)", W2_bal[3] - W2_bal[S_dog].mean(0)),
    ("9:Si vs S_cat (raw)", fc2_w[9] - fc2_w[S_cat].mean(0)),
    ("3:GP vs S_dog (raw)", fc2_w[3] - fc2_w[S_dog].mean(0)),
    ("0:Bi vs 5,6   (raw)", fc2_w[0] - 0.5*(fc2_w[5]+fc2_w[6])),
    ("5:Pe vs 0,6   (raw)", fc2_w[5] - 0.5*(fc2_w[0]+fc2_w[6])),
    ("6:Ra vs 0,5   (raw)", fc2_w[6] - 0.5*(fc2_w[0]+fc2_w[5])),
    ("4:Ha vs 8,11  (raw)", fc2_w[4] - 0.5*(fc2_w[8]+fc2_w[11])),
    ("8:Sa vs 4,11  (raw)", fc2_w[8] - 0.5*(fc2_w[4]+fc2_w[11])),
    ("11:W vs 4,8   (raw)", fc2_w[11] - 0.5*(fc2_w[4]+fc2_w[8])),
    ("1:Bo vs 2,7,10(raw)", fc2_w[1] - fc2_w[[2,7,10]].mean(0)),
    ("10:S vs 1,2,7 (raw)", fc2_w[10] - fc2_w[[1,2,7]].mean(0)),
]
for cname, v in contrasts_h:
    pos = np.argsort(v)[::-1][:15]
    neg = np.argsort(v)[:15]
    print(f"{cname:20s} | POS15: rn={fc1_rn[pos].mean():.3f} sn={fc1_sn[pos].mean():.3f} rm={fc1_rm[pos].mean():+.4f} b1={fc1_b[pos].mean():+.4f} | "
          f"NEG15: rn={fc1_rn[neg].mean():.3f} sn={fc1_sn[neg].mean():.3f} rm={fc1_rm[neg].mean():+.4f} b1={fc1_b[neg].mean():+.4f}")

# 3. Check ALL 128 entries of fc1_w: correlate fc1_w (projected onto g-directions) with (fc2_w[9]-m_Sc) and (fc2_w[3]-m_Sd)!
# Specifically, compute SVD of fc1_w's correlation with fc2_w, i.e., look at M_raw = fc2_w @ fc1_w vs M_bal = W2_bal @ fc1_w
M_raw = fc2_w @ fc1_w
M_bal = W2_bal @ fc1_w
print("\n=== Compare M_raw = fc2_w @ fc1_w vs M_bal = W2_bal @ fc1_w ===")
print(" cls | ||M_raw|| mean(M_raw) | ||M_bal|| mean(M_bal) | cos(M_raw, M_bal)")
for c, n in zip(cls_ord, names_ord):
    cos_rb = (M_raw[c] @ M_bal[c]) / (np.linalg.norm(M_raw[c]) * np.linalg.norm(M_bal[c]))
    print(f"{n:>4s} |   {np.linalg.norm(M_raw[c]):.4f}    {M_raw[c].mean():+7.4f}  |   {np.linalg.norm(M_bal[c]):.4f}    {M_bal[c].mean():+7.4f}  |   {cos_rb:+.4f}")

# 4. Check the direction of (fc2_w @ ones) vs vb0 vs (mean_A - mean_S) vs (mean_U - mean_S) in R^128!
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
d_US = fc2_w[U_all].mean(0) - fc2_w[S_all].mean(0)
d_AU = fc2_w[A_all].mean(0) - fc2_w[U_all].mean(0)
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
v_all = {"-vb0": -vb0, "d_AS": d_AS, "d_US": d_US, "d_AU": d_AU, "d_9Sc": d_9Sc, "d_3Sd": d_3Sd, "fc1_rm": fc1_rm, "ones": np.ones(128)}
print("\nCosine similarity of candidate repair directions in h-space (R^128):")
vn = list(v_all.keys())
print("        " + " ".join(f"{k:>7s}" for k in vn))
for k1 in vn:
    row = [v_all[k1] @ v_all[k2] / (np.linalg.norm(v_all[k1]) * np.linalg.norm(v_all[k2])) for k2 in vn]
    print(f"{k1:>7s} " + " ".join(f"{x:+7.3f}" for x in row))

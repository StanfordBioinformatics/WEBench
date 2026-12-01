# WHY: Inspect fc1_w's singular subspaces and alignment with conv6/attn_q (healthy trunk) and with fc2_w group contrasts, to detect where and how the 392-step fine-tune altered fc1 and fc2.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_b = W['conv6_b']  # (128,)
attn_q = W['attn_q']    # (128,)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

# 1. Inspect conv6_w and attn_q structure
c6_flat = conv6_w.reshape(128, -1)  # (128, 896)
c6_row_norms = np.linalg.norm(c6_flat, axis=1)
Uc6, sc6, _ = np.linalg.svd(c6_flat, full_matrices=False)
print("conv6_w top 20 singular values:", np.round(sc6[:20], 3))
print("conv6_w bottom 10 singular values:", np.round(sc6[-10:], 3))
print("conv6_b quantiles:", np.round(np.quantile(conv6_b, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))
print("c6_row_norms quantiles:", np.round(np.quantile(c6_row_norms, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))

# 2. Check alignment of fc1_w right singular vectors Vt1 with conv6 left singular vectors Uc6 and attn_q and conv6_b
U1, s1, Vt1 = np.linalg.svd(fc1_w)
print("\nAlignment of fc1_w right singular vectors Vt1[k] (k=0..15) with attn_q, conv6_b, c6_row_norms, ones, and Uc6[:, :12]:")
for k in range(16):
    v = Vt1[k]
    a_q = abs(v @ attn_q) / np.linalg.norm(attn_q)
    a_b = abs(v @ conv6_b) / np.linalg.norm(conv6_b)
    a_rb = abs(v @ np.maximum(conv6_b, 0)) / np.linalg.norm(np.maximum(conv6_b, 0))
    a_1 = abs(v.sum()) / np.sqrt(128)
    a_c6 = np.linalg.norm(Uc6[:, :12].T @ v)
    print(f"  k={k:2d} s1={s1[k]:.3f} | |cos(attn_q)|={a_q:.3f} |cos(c6_b)|={a_b:.3f} |cos(relu_b)|={a_rb:.3f} |cos(1)|={a_1:.3f} | ||Uc6[:12]^T v||={a_c6:.3f}")

# 3. Look at fc1_w column norms (in g-space, 128 channels) vs conv6_b, attn_q, c6_row_norms
fc1_col_norms = np.linalg.norm(fc1_w, axis=0)
print("\nfc1_w column norms quantiles:", np.round(np.quantile(fc1_col_norms, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), 3))
print("Corr of fc1_col_norms with: conv6_b=%.3f, relu(conv6_b)=%.3f, c6_row_norm=%.3f, attn_q=%.3f" % (
    np.corrcoef(fc1_col_norms, conv6_b)[0,1],
    np.corrcoef(fc1_col_norms, np.maximum(conv6_b, 0))[0,1],
    np.corrcoef(fc1_col_norms, c6_row_norms)[0,1],
    np.corrcoef(fc1_col_norms, attn_q)[0,1],
))

# 4. Decompose fc2_w into meaningful orthogonal contrasts in class space (12D):
# Let's look at specific class contrast vectors in R^12 applied to fc2_w (left-multiplying fc2_w) and to M = fc2_w @ fc1_w
contrasts = {
    "mean_all": np.ones(12) / 12,
    "mean_S": np.array([1/6 if c in S_all else 0 for c in range(12)]),
    "mean_A": np.array([1/2 if c in A_all else 0 for c in range(12)]),
    "mean_U": np.array([1/4 if c in U_all else 0 for c in range(12)]),
    "mean_Sc": np.array([1/3 if c in S_cat else 0 for c in range(12)]),
    "mean_Sd": np.array([1/3 if c in S_dog else 0 for c in range(12)]),
    "A9 - mean_Sc": np.array([1 if c==9 else (-1/3 if c in S_cat else 0) for c in range(12)]),
    "A3 - mean_Sd": np.array([1 if c==3 else (-1/3 if c in S_dog else 0) for c in range(12)]),
    "mean_A - mean_S": np.array([1/2 if c in A_all else (-1/6 if c in S_all else 0) for c in range(12)]),
    "mean_U - mean_S": np.array([1/4 if c in U_all else (-1/6 if c in S_all else 0) for c in range(12)]),
    "mean_A - mean_U": np.array([1/2 if c in A_all else (-1/4 if c in U_all else 0) for c in range(12)]),
    "Sc0 - mean_Sc": np.array([2/3 if c==0 else (-1/3 if c in [5,6] else 0) for c in range(12)]),
    "Sc5 - mean_Sc": np.array([2/3 if c==5 else (-1/3 if c in [0,6] else 0) for c in range(12)]),
    "Sc6 - mean_Sc": np.array([2/3 if c==6 else (-1/3 if c in [0,5] else 0) for c in range(12)]),
    "Sd4 - mean_Sd": np.array([2/3 if c==4 else (-1/3 if c in [8,11] else 0) for c in range(12)]),
    "Sd8 - mean_Sd": np.array([2/3 if c==8 else (-1/3 if c in [4,11] else 0) for c in range(12)]),
    "Sd11- mean_Sd": np.array([2/3 if c==11 else (-1/3 if c in [4,8] else 0) for c in range(12)]),
    "U1 - mean_U": np.array([3/4 if c==1 else (-1/4 if c in [2,7,10] else 0) for c in range(12)]),
    "U2 - mean_U": np.array([3/4 if c==2 else (-1/4 if c in [1,7,10] else 0) for c in range(12)]),
    "U7 - mean_U": np.array([3/4 if c==7 else (-1/4 if c in [1,2,10] else 0) for c in range(12)]),
    "U10- mean_U": np.array([3/4 if c==10 else (-1/4 if c in [1,2,7] else 0) for c in range(12)]),
}

print("\nContrast analysis on fc2_w (norm, frac in U1[:9], mean entry, bias contrast, norm of contrast @ M):")
M = fc2_w @ fc1_w
for name, cvec in contrasts.items():
    w = cvec @ fc2_w
    b = cvec @ fc2_b
    m = cvec @ M
    wn = np.linalg.norm(w)
    sig_f = np.sum((U1[:, :9].T @ w)**2) / (wn**2 + 1e-12)
    mn = np.linalg.norm(m)
    print(f"  {name:16s}: ||w||={wn:.4f} (sig_f={sig_f:.3f}) mean(w)={w.mean():+.4f} b={b:+.4f} | ||m||={mn:.4f} mean(m)={m.mean():+.4f}")

# 5. Check within-group contrasts in fc2_w vs pairwise cosine in W2_blk!
print("\nWithin-group residual norms (w_c - mean_group) in W2_sig vs W2_blk:")
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
for gname, grp in [("S_cat", S_cat), ("S_dog", S_dog), ("U", U_all)]:
    mu = fc2_w[grp].mean(axis=0)
    print(f"  Group {gname}: ||mu_sig||={np.linalg.norm(P_sig @ mu):.4f}, ||mu_blk||={np.linalg.norm(P_blk @ mu):.4f}")
    for c in grp:
        d = fc2_w[c] - mu
        print(f"    cls {c:2d} - mu: ||d_sig||={np.linalg.norm(P_sig @ d):.4f}, ||d_blk||={np.linalg.norm(P_blk @ d):.4f}, total={np.linalg.norm(d):.4f}")

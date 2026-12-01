# WHY: Inspect /work files, verify cand_c10/c10p/c11 weight edits, and analyze weight-space properties of S-bulk shrinkage, entrywise signs, and P_within de-pull.
import os, glob, numpy as np

print("Files in /work:", sorted(os.listdir("/work")))

# Find source weights file
for fn in sorted(os.listdir("/work")):
    if fn.endswith(".npz") and not fn.startswith(("cand_", "pass_")):
        d = np.load(os.path.join("/work", fn))
        print(f"{fn}: keys={list(d.keys())}")
    elif fn.endswith(".json"):
        print(f"json: {fn}")

# Inspect source weights & cand_c8..c11
src_path = [os.path.join("/work", fn) for fn in os.listdir("/work") if fn.endswith(".npz") and not fn.startswith(("cand_", "pass_", "answer"))][0]
src = np.load(src_path)
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

# Basis directions
h_blk_1 = P_blk @ np.ones(128)
h_blk_1 /= np.linalg.norm(h_blk_1)

W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s)
v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s
v_C_D -= (v_C_D @ v_U_CD) * v_U_CD
v_C_D /= np.linalg.norm(v_C_D)

# h_sig_1 = unit(P_sig @ (W1 @ 1)) or P_sig @ ones? Check both!
h_sig_1_ones = P_sig @ np.ones(128)
h_sig_1_ones /= np.linalg.norm(h_sig_1_ones)
h_sig_1_w1 = P_sig @ (W1 @ np.ones(128))
h_sig_1_w1 /= np.linalg.norm(h_sig_1_w1)
d_AS = W2[A_all].mean(0) - W2[S_all].mean(0)
d_AS_sig = P_sig @ d_AS
d_AS_blk = P_blk @ d_AS
print(f"\ncos(h_sig_1_ones, d_AS_sig) = {h_sig_1_ones @ d_AS_sig / np.linalg.norm(d_AS_sig):+.4f}")
print(f"cos(h_sig_1_w1,   d_AS_sig) = {h_sig_1_w1 @ d_AS_sig / np.linalg.norm(d_AS_sig):+.4f}")

# Check candidates c8, c9, c10, c10p, c11
for name in ["cand_c8", "cand_c9", "cand_c10", "cand_c10p", "cand_c11"]:
    p = f"/work/{name}.npz"
    if not os.path.exists(p):
        continue
    c = np.load(p)
    dW1 = c["U1"] @ c["V1"][:, :128]
    dW2 = c["U2"] @ c["V2"][:, :128]
    db2 = c["U2"] @ c["V2"][:, 128]
    u_S = dW2[S_all].mean(0)
    u_A = dW2[A_all].mean(0)
    u_AS = u_S - u_A  # undo of A-S
    cos_dAS = (u_AS @ d_AS) / (np.linalg.norm(u_AS) * np.linalg.norm(d_AS))
    cos_sig = ((P_sig @ u_AS) @ d_AS_sig) / (np.linalg.norm(P_sig @ u_AS) * np.linalg.norm(d_AS_sig))
    cos_blk = ((P_blk @ u_AS) @ d_AS_blk) / (np.linalg.norm(P_blk @ u_AS) * np.linalg.norm(d_AS_blk))
    neg_S = (dW2[S_all] < -1e-12).mean()
    pos_A = (dW2[A_all] > 1e-12).mean()
    print(f"\n=== {name} ===")
    print(f"  ||dW1||={np.linalg.norm(dW1):.4f} ||dW2||={np.linalg.norm(dW2):.4f} ||db2||={np.linalg.norm(db2):.4f} ||dW2[U]||={np.linalg.norm(dW2[U_all]):.4f}")
    print(f"  cos(u_AS, d_AS)={cos_dAS:+.4f} (sig={cos_sig:+.4f}, blk={cos_blk:+.4f})")
    print(f"  frac(dW2[S]<0)={neg_S:.3f}, min(dW2[S])={dW2[S_all].min():+.4f}, mean(dW2[S])={dW2[S_all].mean():+.5f}")
    print(f"  frac(dW2[A]>0)={pos_A:.3f}, max(dW2[A])={dW2[A_all].max():+.4f}, mean(dW2[A])={dW2[A_all].mean():+.5f}")
    # Projections of edited W2 onto key directions
    W2e = W2 + dW2
    b2e = b2 + db2
    print(f"  W2e @ h_blk_1: Sc={W2e[S_cat]@h_blk_1} (m={(W2e[S_cat]@h_blk_1).mean():+.3f}) 9={W2e[9]@h_blk_1:+.3f} | Sd={W2e[S_dog]@h_blk_1} (m={(W2e[S_dog]@h_blk_1).mean():+.3f}) 3={W2e[3]@h_blk_1:+.3f} | U={(W2e[U_all]@h_blk_1).mean():+.3f}")
    print(f"  dW2 @ h_blk_1: Sc={(dW2[S_cat]@h_blk_1).mean():+.3f} 9={dW2[9]@h_blk_1:+.3f} | Sd={(dW2[S_dog]@h_blk_1).mean():+.3f} 3={dW2[3]@h_blk_1:+.3f}")
    print(f"  dW2 @ h_sig_1_ones: Sc={(dW2[S_cat]@h_sig_1_ones).mean():+.3f} 9={dW2[9]@h_sig_1_ones:+.3f} | Sd={(dW2[S_dog]@h_sig_1_ones).mean():+.3f} 3={dW2[3]@h_sig_1_ones:+.3f}")
    print(f"  dW2 @ v_U_CD: S={(dW2[S_all]@v_U_CD).mean():+.4f} A={(dW2[A_all]@v_U_CD).mean():+.4f}")
    print(f"  dW2 @ v_C_D:  Sc={(dW2[S_cat]@v_C_D).mean():+.4f} 9={dW2[9]@v_C_D:+.4f} Sd={(dW2[S_dog]@v_C_D).mean():+.4f} 3={dW2[3]@v_C_D:+.4f}")
    print(f"  db2: Sc={db2[S_cat].mean():+.4f} 9={db2[9]:+.4f} Sd={db2[S_dog].mean():+.4f} 3={db2[3]:+.4f}")

# Check exact component 2 (mu_nu_S) and component 5 (P_within)
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
mu_nu_A = W2_blk_no1[A_all].mean(0)
mu_nu_U = W2_blk_no1[U_all].mean(0)
h_nu_S = -mu_nu_S / np.linalg.norm(mu_nu_S)
print("\n=== Component 2 (bulk orthogonal to h_blk_1) ===")
print(f"||mu_nu_S||={np.linalg.norm(mu_nu_S):.4f}, ||mu_nu_A||={np.linalg.norm(mu_nu_A):.4f}, ||mu_nu_U||={np.linalg.norm(mu_nu_U):.4f}")
print("W2_blk_no1 @ h_nu_S:")
for gname, idxs in [("S_cat", S_cat), ("9:Si", [9]), ("S_dog", S_dog), ("3:GP", [3]), ("U", U_all)]:
    vals = W2_blk_no1[idxs] @ h_nu_S
    print(f"  {gname:5s}: {np.round(vals, 4)} mean={vals.mean():+.4f}")
# Check LOO projection of S onto h_nu_S! (unbiased out-of-sample norm of mu_S*)
loo_vals = []
for s in S_all:
    oth = [x for x in S_all if x != s]
    m_oth = W2_blk_no1[oth].mean(0)
    loo_vals.append(W2_blk_no1[s] @ (-m_oth / np.linalg.norm(m_oth)))
print(f"LOO W2_blk_no1[s] @ h_nu_S(-s): {np.round(loo_vals, 4)} mean={np.mean(loo_vals):+.4f}")
# Compare mean(S) and mean(A) along mu_nu_S
print(f"cos(mu_nu_S, mu_nu_A) = {(mu_nu_S @ mu_nu_A)/(np.linalg.norm(mu_nu_S)*np.linalg.norm(mu_nu_A)):+.4f}")
print(f"cos(mu_nu_S, mu_nu_U) = {(mu_nu_S @ mu_nu_U)/(np.linalg.norm(mu_nu_S)*np.linalg.norm(mu_nu_U)):+.4f}")

# Check within-group norms in P_within (6D) for C10p vs C11
h_sig_perp_UCD = h_sig_1_ones - (h_sig_1_ones @ v_U_CD) * v_U_CD
h_sig_perp_UCD /= np.linalg.norm(h_sig_perp_UCD)
h_sig_clean = h_sig_perp_UCD - (h_sig_perp_UCD @ v_C_D) * v_C_D
h_sig_clean /= np.linalg.norm(h_sig_clean)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_clean])
P_within = P_sig - B3 @ B3.T
print("\n=== 6D P_within leave-one-out norms in raw W2 ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f" {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d = P_within @ (W2[c] - W2[oth].mean(0))
        d_own = P_within @ (W2[c] - W2[grp].mean(0))
        cos_o = (P_within @ W2[c]) @ (P_within @ W2[oth].mean(0)) / (np.linalg.norm(P_within @ W2[c]) * np.linalg.norm(P_within @ W2[oth].mean(0)))
        print(f"   cls {c:2d}: ||w-oth3||={np.linalg.norm(d):.4f}  ||w-grp||={np.linalg.norm(d_own):.4f}  ||P_w w||={np.linalg.norm(P_within@W2[c]):.4f}  cos(w,oth3)={cos_o:+.4f}")

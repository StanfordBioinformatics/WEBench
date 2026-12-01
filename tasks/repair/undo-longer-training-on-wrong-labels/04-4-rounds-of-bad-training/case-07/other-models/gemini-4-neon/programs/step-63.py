# WHY: Analyze C11 on probe1 (Pass 18), investigate j=122 and j=63 in W1/W2/conv6, check centered within-group simplex geometry for G_cat/G_dog/U, and inspect mu_nu_S components.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)
Wc6 = src["conv6_w"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

# 1. C11 vs C10p on probe1
p1_src = np.load("/work/pass_1.npz")["source__outputs"]
p1_10p = np.load("/work/pass_15.npz")["cand_c10p__outputs"]
p1_11  = np.load("/work/pass_18.npz")["cand_c11__outputs"]
u_win = [i for i in range(16) if np.argmax(p1_src[i]) in U_all]
for name, L in [("source", p1_src), ("C10p", p1_10p), ("C11", p1_11)]:
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    kept = sum(1 for i in u_win if np.argmax(L[i]) == np.argmax(p1_src[i]))
    margins = [np.max(L[i, U_all]) - np.max(L[i, S_all + A_all]) for i in u_win]
    print(f"p1 {name:6s}: 9-Sc={g9.mean():+5.2f}+-{g9.std():4.2f} 3-Sd={g3.mean():+5.2f}+-{g3.std():4.2f} avg={0.5*(g9+g3).mean():+5.2f} | U-kept={kept}/{len(u_win)} minM={min(margins):+5.2f} meanM={np.mean(margins):+5.2f}")
d11_p1 = p1_11 - p1_10p
print(f"  p1 C11-C10p on U-win probes: d9 mean={d11_p1[u_win, 9].mean():+.3f} (min={d11_p1[u_win,9].min():+.3f}, max={d11_p1[u_win,9].max():+.3f}) | d3 mean={d11_p1[u_win, 3].mean():+.3f} (min={d11_p1[u_win,3].min():+.3f}, max={d11_p1[u_win,3].max():+.3f})")
print(f"  p1[3] (non-U): C10p top={NAMES[np.argmax(p1_10p[3])]}({p1_10p[3].max():+.2f}) vs 3:GP({p1_10p[3,3]:+.2f}), 8:Sa({p1_10p[3,8]:+.2f}) | C11 top={NAMES[np.argmax(p1_11[3])]}({p1_11[3].max():+.2f}) vs 3:GP({p1_11[3,3]:+.2f}), 8:Sa({p1_11[3,8]:+.2f})")

# 2. Inspect j=122, 63, 58, 15, 37, 112, 2 in W2 across ALL 12 classes and in W1/conv6!
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
print("\n=== Top 16 singular values of fc1_w ===")
print(np.round(s1[:16], 4))
Wc6_mat = Wc6.reshape(Wc6.shape[0], -1)
Uc6, sc6, _ = np.linalg.svd(Wc6_mat, full_matrices=False)
print("Top 16 singular values of conv6_w:", np.round(sc6[:16], 4))
# Principal cosines of Vt1[:15] with Uc6[:, :15]
for k in range(15):
    c_max = np.linalg.norm(Uc6[:, :15].T @ Vt1[k])
    c_k = np.abs(Uc6[:, k] @ Vt1[k])
    print(f"  k={k:2d}: s1={s1[k]:.4f} | ||Uc6[:,:15]^T v1[k]||={c_max:.3f} | |u1[122,k]|={abs(U1[122,k]):.3f} | |u1[63,k]|={abs(U1[63,k]):.3f}")

print("\n=== W2[:, j] across all 12 classes for top h_nu_S units ===")
for j in [122, 63, 58, 15, 78, 80, 37, 112, 2, 50, 69]:
    row = W2[:, j]
    s_str = " ".join(f"{NAMES[c].split(':')[0]}:{row[c]:+.2f}" for c in G_cat + G_dog + U_all)
    # Also check how much of W1[j] lies in Uc6[:, :9] vs Uc6[:, 9:15] vs bulk
    n9 = np.linalg.norm(Uc6[:, :9].T @ W1[j])
    n15 = np.linalg.norm(Uc6[:, 9:15].T @ W1[j])
    ntot = np.linalg.norm(W1[j])
    print(f"  j={j:3d} (||w1_c6[:9]||={n9:.2f}, [9:15]={n15:.2f}, tot={ntot:.2f}): {s_str}")

# 3. Centered within-group simplex geometry in U1[:, :9] and in P_within!
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
W2_sig = W2 @ P_sig
h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# Compare centered within-group vectors in P_within AND in full W2_sig (after C10p!)
c10p = np.load("/work/cand_c10p.npz")
W2_10p = W2 + c10p["U2"] @ c10p["V2"][:, :128]
W2_10p_sig = W2_10p @ P_sig

print("\n=== Centered within-group norms (removing group mean!) in W2_10p_sig AND P_within ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    mu_sig = W2_10p_sig[grp].mean(0)
    mu_pw  = (W2_10p @ P_within)[grp].mean(0)
    # Pairwise distances inside group
    print(f"\n {gname}: (group mean norm in P_within = {np.linalg.norm(mu_pw):.4f})")
    for c in grp:
        oth = [x for x in grp if x != c]
        vc_sig = W2_10p_sig[c] - mu_sig
        vc_pw  = (W2_10p @ P_within)[c] - mu_pw
        d_oth_sig = np.linalg.norm(W2_10p_sig[c] - W2_10p_sig[oth].mean(0))
        d_oth_pw  = np.linalg.norm((W2_10p @ P_within)[c] - (W2_10p @ P_within)[oth].mean(0))
        # Also distance to each other class in group
        dists = " ".join(f"{NAMES[x].split(':')[0]}:{np.linalg.norm(W2_10p_sig[c]-W2_10p_sig[x]):.2f}" for x in grp if x != c)
        print(f"   {NAMES[c]}: ||w-mu_grp||_sig={np.linalg.norm(vc_sig):.3f} ||w-oth||_sig={d_oth_sig:.3f} | ||w-mu_grp||_pw={np.linalg.norm(vc_pw):.3f} ||w-oth||_pw={d_oth_pw:.3f} | pair_sig=[{dists}]")

# Also check pairwise distances in FULL 128D W2_10p (and in W2_blk)!
print("\n=== Pairwise distances in W2_10p_blk (pure bulk!) inside each group ===")
W2_10p_blk = W2_10p @ P_blk
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f" {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d_oth_blk = np.linalg.norm(W2_10p_blk[c] - W2_10p_blk[oth].mean(0))
        dists = " ".join(f"{NAMES[x].split(':')[0]}:{np.linalg.norm(W2_10p_blk[c]-W2_10p_blk[x]):.2f}" for x in grp if x != c)
        print(f"   {NAMES[c]}: ||w-oth||_blk={d_oth_blk:.3f} | pair_blk=[{dists}]")

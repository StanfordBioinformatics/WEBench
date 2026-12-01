# WHY: Inspect exact 9D U1[:, :9] coordinates of all 12 breeds, derive analytic P_within de-pull + coupled quadratic Voronoi offset, check 2-variable MMSE bulk separation, and verify fc1 has no A-vs-S shrinkage.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
b1 = src["fc1_b"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)
Wc6 = src["conv6_w"].astype(np.float64).reshape(128, -1)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig
h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)

c10p = np.load("/work/cand_c10p.npz")
W2_10p = W2 + c10p["U2"] @ c10p["V2"][:, :128]

# 1. Print 9D coords of W2_10p in U1[:, :9]
C9 = W2_10p @ U1[:, :9]
print("=== W2_10p coordinates in U1[:, 0..8] ===")
print("cls  | " + " ".join(f"  u{k}  " for k in range(9)) + " | ||sig||")
for grp_name, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"--- {grp_name} ---")
    for c in grp:
        row = " ".join(f"{C9[c, k]:+6.3f}" for k in range(9))
        print(f"{NAMES[c]:4s} | {row} | {np.linalg.norm(C9[c]):.4f}")

# 2. Check exact coupled Voronoi offset when de-pulling 9:Si and 3:GP in P_within!
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# Quadratic Voronoi slope a on U_all (using W2_sig_p1 = W2_sig minus h_sig_1? Check!)
W2_sig_p1 = W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1)
a_vor, b_vor = np.polyfit(np.sum(W2_sig_p1[U_all]**2, axis=1), W2_blk[U_all] @ h_blk_1, 1)
print(f"\n=== Coupled quadratic Voronoi effect of P_within de-pull (a_vor = {a_vor:.4f}) ===")
dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))
for gamma in [0.0, 0.25, 0.35, 0.50, 0.70]:
    w9_new = W2_10p[9] + gamma * dw9
    w3_new = W2_10p[3] + gamma * dw3
    dn9 = np.sum((P_sig @ w9_new)**2) - np.sum((P_sig @ W2_10p[9])**2)
    dn3 = np.sum((P_sig @ w3_new)**2) - np.sum((P_sig @ W2_10p[3])**2)
    # Also compute ||P_within @ (w_new - mean(S_g))||
    d9_pw = np.linalg.norm(P_within @ (w9_new - W2_10p[S_cat].mean(0)))
    d3_pw = np.linalg.norm(P_within @ (w3_new - W2_10p[S_dog].mean(0)))
    print(f"  gamma={gamma:.2f}: 9:Si ||w-Sc||_pw={d9_pw:.3f} d(||sig||^2)={dn9:+.4f} vor_dh_blk1={a_vor*dn9:+.4f} | 3:GP ||w-Sd||_pw={d3_pw:.3f} d(||sig||^2)={dn3:+.4f} vor_dh_blk1={a_vor*dn3:+.4f}")

# 3. Check analytic derivation of gamma from AdamW pull model:
# Model: w_a_damaged = (1-beta)*w_a_healthy + beta*w_bar_Sg + common_shift
# Then ||w_a_dam - w_bar_Sg||_pw = (1-beta)*||w_a_hlth - w_bar_Sg||_pw
# Estimate ||w_a_hlth - w_bar_Sg||_pw by mean_{s in S_g} ||w_s - mean(oth2 in S_g)||_pw?
# Careful! In a 4-class regular simplex of edge L, distance of vertex to mean of other 3 is sqrt(2/3)*L,
# while distance of a vertex in a 3-class subset to mean of other 2 is sqrt(3/4)*L = 1.061 * sqrt(2/3)*L!
# Let's check the exact geometric ratio on U_all (4 healthy classes)!
print("\n=== Exact 4-class vs 3-class simplex check on healthy U_all (in P_within) ===")
for u in U_all:
    oth3 = [x for x in U_all if x != u]
    d3 = np.linalg.norm(P_within @ (W2[u] - W2[oth3].mean(0)))
    # average distance of each x in oth3 to mean of other 2 in oth3
    d2s = [np.linalg.norm(P_within @ (W2[x] - W2[[y for y in oth3 if y != x]].mean(0))) for x in oth3]
    print(f"  holdout {NAMES[u]}: ||u - mean(oth3)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={d3/np.mean(d2s):.3f}")
for gname, a, S_g in [("G_cat", 9, S_cat), ("G_dog", 3, S_dog)]:
    d3 = np.linalg.norm(P_within @ (W2[a] - W2[S_g].mean(0)))
    d2s = [np.linalg.norm(P_within @ (W2[s] - W2[[y for y in S_g if y != s]].mean(0))) for s in S_g]
    ratio = d3 / np.mean(d2s)
    # In a regular simplex, expected ratio is sqrt(2/3)/sqrt(3/4) = sqrt(8/9) = 0.9428!
    # So (1-beta) ~ ratio / 0.9428 -> gamma = beta / (1-beta) = (0.9428 / ratio) - 1
    one_minus_beta = ratio / np.sqrt(8/9)
    print(f"  {gname} ({NAMES[a]}): ||a - mean(S_g)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={ratio:.3f} -> est (1-beta)={one_minus_beta:.3f}")

# 4. Also check in W2_blk_no1 (within-group bulk distances of A vs S)!
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
print("\n=== Same 4-class vs 3-class check in W2_blk_no1 ===")
for u in U_all:
    oth3 = [x for x in U_all if x != u]
    d3 = np.linalg.norm(W2_blk_no1[u] - W2_blk_no1[oth3].mean(0))
    d2s = [np.linalg.norm(W2_blk_no1[x] - W2_blk_no1[[y for y in oth3 if y != x]].mean(0)) for x in oth3]
    print(f"  holdout {NAMES[u]}: ||u - mean(oth3)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={d3/np.mean(d2s):.3f}")
for gname, a, S_g in [("G_cat", 9, S_cat), ("G_dog", 3, S_dog)]:
    d3 = np.linalg.norm(W2_blk_no1[a] - W2_blk_no1[S_g].mean(0))
    d2s = [np.linalg.norm(W2_blk_no1[s] - W2_blk_no1[[y for y in S_g if y != s]].mean(0)) for s in S_g]
    ratio = d3 / np.mean(d2s)
    print(f"  {gname} ({NAMES[a]}): ||a - mean(S_g)||={d3:.3f}, mean||s - mean(oth2)||={np.mean(d2s):.3f}, ratio={ratio:.3f}")

# 5. Check fc1_w gain along dw9 and dw3 (backprojected through W1^T -> conv6_w)!
print("\n=== Check fc1_w gain along A-vs-S_g directions (dw9, dw3) vs S-vs-S directions ===")
Uc6, sc6, _ = np.linalg.svd(Wc6, full_matrices=False)
for label, v in [
    ("dw9 (9-Sc)", dw9),
    ("dw3 (3-Sd)", dw3),
    ("0-5 (Bi-Pe)", P_within @ (W2[0] - W2[5])),
    ("0-6 (Bi-Ra)", P_within @ (W2[0] - W2[6])),
    ("4-8 (Ha-Sa)", P_within @ (W2[4] - W2[8])),
    ("8-11(Sa-Wh)", P_within @ (W2[8] - W2[11])),
    ("1-10(Bo-Sp)", P_within @ (W2[1] - W2[10])),
    ("2-7 (BS-RB)", P_within @ (W2[2] - W2[7])),
]:
    vn = v / np.linalg.norm(v)
    g_w1 = W1.T @ vn
    gain = np.linalg.norm(g_w1)
    # Alignment with conv6 top-9 singular subspace
    c6_align = np.linalg.norm(Uc6[:, :9].T @ g_w1) / gain
    c6_gain = np.linalg.norm(Wc6.T @ (g_w1 / gain))
    print(f"  {label:12s}: ||W1^T v||={gain:.4f}, ||Uc6[:,:9]^T g||/||g||={c6_align:.4f}, ||Wc6^T g_hat||={c6_gain:.4f}, ratio={gain/c6_gain:.4f}")

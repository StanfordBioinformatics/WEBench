# WHY: Analyze Pass 5 source logits on probe2.npy and construct unbiased, zero-self-correlation analytic candidates C4 and C5 from weights alone.
import numpy as np

L0_p2 = np.load('/work/pass_5.npz')['source__outputs']  # (16, 12)

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
Aff   = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

p2_names = [
    "0:Birman*", "1:Persian*", "2:Ragdoll*", "3:Siamese*",
    "4:Havanese*", "5:Samoyed*", "6:Wheaten*", "7:GtPyr*",
    "8:Bombay*", "9:BritSh*", "10:RussBl*", "11:Sphynx*",
    "12:WhtDogGr", "13:ColPtCat", "14:WhtDogBl", "15:TanDogIn"
]

print("=== Pass 5: source on probe2.npy ===")
print("probe       |  S_cat   9:Si (9-Sc) top_Sc |  S_dog   3:GP (3-Sd) top_Sd |    U   top_U | argmax")
for i in range(16):
    sc = L0_p2[i, S_cat].mean(); a9 = L0_p2[i, 9]; top_sc = name_map[S_cat[np.argmax(L0_p2[i, S_cat])]]
    sd = L0_p2[i, S_dog].mean(); a3 = L0_p2[i, 3]; top_sd = name_map[S_dog[np.argmax(L0_p2[i, S_dog])]]
    u  = L0_p2[i, U_all].mean(); top_u = name_map[U_all[np.argmax(L0_p2[i, U_all])]]
    am = name_map[L0_p2[i].argmax()]
    print(f"{p2_names[i]:11s} | {sc:+6.2f} {a9:+6.2f} ({a9-sc:+5.2f}) {top_sc:>4s}  | {sd:+6.2f} {a3:+6.2f} ({a3-sd:+5.2f}) {top_sd:>4s}  | {u:+6.2f}  {top_u:>4s}  | {am}")

# Now build unbiased analytic candidates C4 and C5 purely from weights!
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

h_sig_1 = unit(P_sig @ (fc1_w @ np.ones(128)))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T

# Unbiased bulk direction from the 6 suppressed classes (h_blk_S) and leave-one-out shift magnitudes!
h_blk_S = unit(-W2_blk[S_all].mean(0))
shifts_blk_loo = {}
for c in Aff:
    if c in S_all:
        oth_S = [x for x in S_all if x != c]
        v_loo = unit(-W2_blk[oth_S].mean(0))
    else:
        v_loo = h_blk_S
    a_l, b_l = np.linalg.lstsq(A_lin, (W2_blk @ v_loo)[U_all], rcond=None)[0]
    shifts_blk_loo[c] = (W2_blk[c] @ v_loo) - (a_l * sig_p1_n[c] + b_l)  # negative for S, positive for A

mean_shift_S_blk = np.mean([shifts_blk_loo[c] for c in S_all])  # negative
mean_shift_A_blk = np.mean([shifts_blk_loo[c] for c in A_all])  # positive
f_S = (-mean_shift_S_blk) / (mean_shift_A_blk - mean_shift_S_blk)
f_A = (mean_shift_A_blk)  / (mean_shift_A_blk - mean_shift_S_blk)
print(f"\nExact LOO bulk AdamW split ratio: mean_S={mean_shift_S_blk:+.4f}, mean_A={mean_shift_A_blk:+.4f} -> f_S={f_S:.4f}, f_A={f_A:.4f}")

# Signal shift along h_sig_1 (ROLE-LEVEL ADDITIVE, preserving within-group differences!):
gap_sig_global = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_1
gap_sig_cat    = (fc2_w[9] - fc2_w[S_cat].mean(0)) @ h_sig_1
gap_sig_dog    = (fc2_w[3] - fc2_w[S_dog].mean(0)) @ h_sig_1
print(f"h_sig_1 gaps: global={gap_sig_global:+.4f}, cat={gap_sig_cat:+.4f}, dog={gap_sig_dog:+.4f}")

# Bias shift (role-level additive!):
gap_b_global = fc2_b[A_all].mean() - fc2_b[S_all].mean()
print(f"fc2_b gap: global={gap_b_global:+.4f} (S_mean={fc2_b[S_all].mean():+.4f}, A_mean={fc2_b[A_all].mean():+.4f}, U_mean={fc2_b[U_all].mean():+.4f})")

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C4: LOO bulk along h_blk_S + global role-level additive h_sig_1 (f_S : f_A) + role-level additive fc2_b ---
dW2_c4 = np.zeros_like(fc2_w)
db2_c4 = np.zeros_like(fc2_b)
for c in S_all:
    # Undo bulk shift using LOO magnitude along h_blk_S (note: using v_loo direction avoids self-subtraction!)
    oth_S = [x for x in S_all if x != c]
    v_loo = unit(-W2_blk[oth_S].mean(0))
    dW2_c4[c] = (-shifts_blk_loo[c]) * v_loo + (f_S * gap_sig_global) * h_sig_1
    db2_c4[c] = f_S * gap_b_global
for c in A_all:
    dW2_c4[c] = (-shifts_blk_loo[c]) * h_blk_S - (f_A * gap_sig_global) * h_sig_1
    db2_c4[c] = -f_A * gap_b_global
save_cand('/work/cand_c4.npz', dW2_c4, db2_c4)

# --- Candidate C5: Same as C4, PLUS:
#   (1) secondary bulk shift along h_blk_2 = unit(ortho(P_blk @ (m_U - m_S), h_blk_S))
#       wait: check if P_blk @ (m_U - m_S) perp to h_blk_S separates A > U > S cleanly!
#   (2) per-group additive h_sig_1 (gap_sig_cat for G_cat, gap_sig_dog for G_dog) ---
h_blk_US_rem = P_blk @ (fc2_w[U_all].mean(0) - fc2_w[S_all].mean(0))
h_blk_US_rem = h_blk_US_rem - (h_blk_US_rem @ h_blk_S) * h_blk_S
h_blk_2 = unit(h_blk_US_rem)
print("\nCheck h_blk_2 (P_blk @ (U - S) perp to h_blk_S) projections across all 12 classes:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk[c] @ h_blk_2:+.4f}")

# Wait: also check P_blk @ (A - S) perp to h_blk_S vs h_blk_2!
h_blk_AS_rem = P_blk @ (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0))
h_blk_AS_rem = h_blk_AS_rem - (h_blk_AS_rem @ h_blk_S) * h_blk_S
print(f"cos(h_blk_2, h_blk_AS_rem) = {h_blk_2 @ unit(h_blk_AS_rem):+.4f}")

# Build C5 using ONLY h_blk_S (per-class LOO) + per-group additive h_sig_1 + uniform shift along h_blk_1_perp (P_blk@1 perp to h_blk_S)!
# WAIT: check P_blk @ ones perp to h_blk_S first! That uses ZERO fc2_w!
h_blk_1_rem = (P_blk @ np.ones(128))
h_blk_1_rem = h_blk_1_rem - (h_blk_1_rem @ h_blk_S) * h_blk_S
h_blk_1_rem = unit(h_blk_1_rem)
print("\nCheck h_blk_1_rem (P_blk@ones perp to h_blk_S) projections across all 12 classes:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk[c] @ h_blk_1_rem:+.4f}")

# Build C5: LOO bulk (h_blk_S) + role-level additive h_blk_1_rem + per-group additive h_sig_1 + role-level fc2_b
gap_b1r = (W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0)) @ h_blk_1_rem
print(f"gap along h_blk_1_rem (A - S) = {gap_b1r:+.4f} (A={W2_blk[A_all].mean(0)@h_blk_1_rem:+.4f}, U={W2_blk[U_all].mean(0)@h_blk_1_rem:+.4f}, S={W2_blk[S_all].mean(0)@h_blk_1_rem:+.4f})")

dW2_c5 = np.zeros_like(fc2_w)
db2_c5 = np.zeros_like(fc2_b)
for c in S_cat:
    oth_S = [x for x in S_all if x != c]
    v_loo = unit(-W2_blk[oth_S].mean(0))
    dW2_c5[c] = (-shifts_blk_loo[c]) * v_loo + (f_S * gap_b1r) * h_blk_1_rem + (f_S * gap_sig_cat) * h_sig_1
    db2_c5[c] = f_S * gap_b_global
for c in S_dog:
    oth_S = [x for x in S_all if x != c]
    v_loo = unit(-W2_blk[oth_S].mean(0))
    dW2_c5[c] = (-shifts_blk_loo[c]) * v_loo + (f_S * gap_b1r) * h_blk_1_rem + (f_S * gap_sig_dog) * h_sig_1
    db2_c5[c] = f_S * gap_b_global
dW2_c5[9] = (-shifts_blk_loo[9]) * h_blk_S - (f_A * gap_b1r) * h_blk_1_rem - (f_A * gap_sig_cat) * h_sig_1
db2_c5[9] = -f_A * gap_b_global
dW2_c5[3] = (-shifts_blk_loo[3]) * h_blk_S - (f_A * gap_b1r) * h_blk_1_rem - (f_A * gap_sig_dog) * h_sig_1
db2_c5[3] = -f_A * gap_b_global
save_cand('/work/cand_c5.npz', dW2_c5, db2_c5)

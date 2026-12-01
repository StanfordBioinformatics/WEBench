# WHY: Compare C6, C7, C4, C3, and source quantitatively on probe1 and probe2, and investigate the +0.12 baseline offset between G_cat and G_dog on h_blk_1.
import numpy as np

L0_p1 = np.load('/work/pass_1.npz')['source__outputs']
L3_p1 = np.load('/work/pass_4.npz')['cand_c3__outputs']
L6_p1 = np.load('/work/pass_9.npz')['cand_c6__outputs']

L0_p2 = np.load('/work/pass_5.npz')['source__outputs']
L4_p2 = np.load('/work/pass_6.npz')['cand_c4__outputs']
L3_p2 = np.load('/work/pass_7.npz')['cand_c3__outputs']
L6_p2 = np.load('/work/pass_8.npz')['cand_c6__outputs']
L7_p2 = np.load('/work/pass_10.npz')['cand_c7__outputs']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]

print("=== PROBE2 group gaps across source, C4, C3, C6, C7 ===")
for gname, idxs in [("Cat probes (5)", cat_idx), ("Dog probes (7)", dog_idx), ("U probes (4)  ", u_idx), ("ALL (16)      ", list(range(16)))]:
    print(f"\n{gname}:")
    for mname, L in [("source", L0_p2), ("C4    ", L4_p2), ("C3    ", L3_p2), ("C6    ", L6_p2), ("C7    ", L7_p2)]:
        g9 = (L[idxs, 9] - L[idxs][:, S_cat].mean(1)).mean()
        g3 = (L[idxs, 3] - L[idxs][:, S_dog].mean(1)).mean()
        g9_s = (L[idxs, 9] - L[idxs][:, S_cat].mean(1)).std()
        g3_s = (L[idxs, 3] - L[idxs][:, S_dog].mean(1)).std()
        mSc = L[idxs][:, S_cat].mean(); m9 = L[idxs, 9].mean()
        mSd = L[idxs][:, S_dog].mean(); m3 = L[idxs, 3].mean()
        mU  = L[idxs][:, U_all].mean()
        print(f"  {mname}: Sc={mSc:+5.2f} 9={m9:+5.2f} (9-Sc={g9:+5.2f}±{g9_s:.2f}) | Sd={mSd:+5.2f} 3={m3:+5.2f} (3-Sd={g3:+5.2f}±{g3_s:.2f}) | U={mU:+5.2f}")

print("\n=== PROBE1 group gaps across source, C3, C6 ===")
for mname, L in [("source", L0_p1), ("C3    ", L3_p1), ("C6    ", L6_p1)]:
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    u_wins_src = [i for i in range(16) if L0_p1[i].argmax() in U_all]
    u_kept = sum(L[i].argmax() == L0_p1[i].argmax() for i in u_wins_src)
    print(f"  {mname}: 9-Sc={g9.mean():+5.2f}±{g9.std():.2f}, 3-Sd={g3.mean():+5.2f}±{g3.std():.2f} | U-wins preserved: {u_kept}/{len(u_wins_src)}")
    print("    per-breed mean:", " ".join(f"{n}:{L[:,c].mean():+5.2f}" for c, n in zip(cls_ord, names_ord)))

print("\n=== PROBE2 per-breed mean logits (on Cat probes / Dog probes / ALL 16) for C6 and C7 ===")
print(" cls |  C6(Cat)  C6(Dog)  C6(ALL) |  C7(Cat)  C7(Dog)  C7(ALL)")
for c, n in zip(cls_ord, names_ord):
    print(f" {n:>4s} |  {L6_p2[cat_idx,c].mean():+7.2f}  {L6_p2[dog_idx,c].mean():+7.2f}  {L6_p2[:,c].mean():+7.2f} | "
          f" {L7_p2[cat_idx,c].mean():+7.2f}  {L7_p2[dog_idx,c].mean():+7.2f}  {L7_p2[:,c].mean():+7.2f}")

# Check WHY C6 still had 9-Sc = +1.36 on Cat probes and 3-Sd = +2.10 on Dog probes (and C7 had +1.47 and +1.70)!
# Notice: on ALL 16 of probe2:
#   C6: 9-Sc = +0.77, 3-Sd = +1.50 (avg = +1.14)
#   C7: 9-Sc = +0.99, 3-Sd = +1.13 (avg = +1.06)
#   On ALL 16 of probe1:
#   C6: 9-Sc = ?, 3-Sd = ?
# Wait: CHECK WHY C6/C7 STILL HAVE ~+1.1 LOGIT RESIDUAL ON PROBE2!
# Compute the EXACT weight norm of (dW_c6[S] - dW_c6[A]) vs d_AS, and check what's in the residual!
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T; P_blk = U1[:, 9:] @ U1[:, 9:].T
c6 = np.load('/work/cand_c6.npz'); dW6 = c6['U2'] @ c6['V2'][:, :128]
c7 = np.load('/work/cand_c7.npz'); dW7 = c7['U2'] @ c7['V2'][:, :128]
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
g6 = dW6[S_all].mean(0) - dW6[A_all].mean(0)
g7 = dW7[S_all].mean(0) - dW7[A_all].mean(0)
print(f"\n||d_AS|| = {np.linalg.norm(d_AS):.4f} (sig={np.linalg.norm(P_sig@d_AS):.4f}, blk={np.linalg.norm(P_blk@d_AS):.4f})")
print(f"||g6||   = {np.linalg.norm(g6):.4f} (sig={np.linalg.norm(P_sig@g6):.4f}, blk={np.linalg.norm(P_blk@g6):.4f}) | g6@unit(d_AS)={g6@d_AS/np.linalg.norm(d_AS):.4f}")
print(f"||g7||   = {np.linalg.norm(g7):.4f} (sig={np.linalg.norm(P_sig@g7):.4f}, blk={np.linalg.norm(P_blk@g7):.4f}) | g7@unit(d_AS)={g7@d_AS/np.linalg.norm(d_AS):.4f}")
rem6 = d_AS - g6
print(f"Residual (d_AS - g6): norm={np.linalg.norm(rem6):.4f}, sig={np.linalg.norm(P_sig@rem6):.4f}, blk={np.linalg.norm(P_blk@rem6):.4f}")
# Break down P_blk @ rem6 along h_blk_1, h_nu_S, and rem_3d!
ones = np.ones(128)
h_blk_1 = P_blk @ ones; h_blk_1 /= np.linalg.norm(h_blk_1)
W2_blk = fc2_w @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
h_nu_S = -W2_blk_no1[S_all].mean(0); h_nu_S /= np.linalg.norm(h_nu_S)
print(f"  rem6 @ h_blk_1 = {rem6 @ h_blk_1:+.4f} (should be ~0!)")
print(f"  rem6 @ h_nu_S  = {rem6 @ h_nu_S:+.4f} (recall wiener_c=0.69 vs 1.0, and A=-0.095 on h_nu_S!)")
rem6_blk_orth = P_blk @ rem6 - (rem6 @ h_blk_1)*h_blk_1 - (rem6 @ h_nu_S)*h_nu_S
print(f"  ||rem6_blk_orth|| = {np.linalg.norm(rem6_blk_orth):.4f}")

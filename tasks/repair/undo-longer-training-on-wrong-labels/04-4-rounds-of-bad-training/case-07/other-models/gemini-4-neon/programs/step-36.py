# WHY: Analyze Passes 5-7 (source, C4, C3) on probe2.npy to diagnose why C4 left a +2.4 to +3.6 logit gap and C3 over-corrected 9:Si while still leaving a +1.7 gap on 3:GP.
import numpy as np

L0 = np.load('/work/pass_5.npz')['source__outputs']
L4 = np.load('/work/pass_6.npz')['cand_c4__outputs']
L3 = np.load('/work/pass_7.npz')['cand_c3__outputs']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

p2_names = [
    "0:Birman*", "1:Persian*", "2:Ragdoll*", "3:Siamese*",
    "4:Havanese*", "5:Samoyed*", "6:Wheaten*", "7:GtPyr*",
    "8:Bombay*", "9:BritSh*", "10:RussBl*", "11:Sphynx*",
    "12:WhtDogGr", "13:ColPtCat", "14:WhtDogBl", "15:TanDogIn"
]

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]

print("=== Per-probe comparison on probe2.npy: (9-Sc, 3-Sd, argmax) for source, C4, C3 ===")
print("probe       | src:  9-Sc   3-Sd   am  | C4:   9-Sc   3-Sd   am  | C3:   9-Sc   3-Sd   am  | C4(9-maxSc) C4(3-maxSd) | C3(9-maxSc) C3(3-maxSd)")
for i in range(16):
    s9 = L0[i,9]-L0[i,S_cat].mean(); s3 = L0[i,3]-L0[i,S_dog].mean(); sam = name_map[L0[i].argmax()]
    c4_9 = L4[i,9]-L4[i,S_cat].mean(); c4_3 = L4[i,3]-L4[i,S_dog].mean(); c4am = name_map[L4[i].argmax()]
    c3_9 = L3[i,9]-L3[i,S_cat].mean(); c3_3 = L3[i,3]-L3[i,S_dog].mean(); c3am = name_map[L3[i].argmax()]
    c4_9m = L4[i,9]-L4[i,S_cat].max(); c4_3m = L4[i,3]-L4[i,S_dog].max()
    c3_9m = L3[i,9]-L3[i,S_cat].max(); c3_3m = L3[i,3]-L3[i,S_dog].max()
    print(f"{p2_names[i]:11s} | {s9:+6.2f} {s3:+6.2f} {sam:>4s}| {c4_9:+6.2f} {c4_3:+6.2f} {c4am:>4s}| {c3_9:+6.2f} {c3_3:+6.2f} {c3am:>4s}|   {c4_9m:+6.2f}      {c4_3m:+6.2f}    |   {c3_9m:+6.2f}      {c3_3m:+6.2f}")

print("\n=== Mean group gaps by probe type (Cat probes, Dog probes, U probes) ===")
for gname, idxs in [("Cat probes (5)", cat_idx), ("Dog probes (7)", dog_idx), ("U probes (4)  ", u_idx), ("ALL (16)      ", list(range(16)))]:
    print(f"\n{gname}:")
    for mname, L in [("source", L0), ("C4    ", L4), ("C3    ", L3)]:
        g9 = (L[idxs, 9] - L[idxs][:, S_cat].mean(1)).mean()
        g3 = (L[idxs, 3] - L[idxs][:, S_dog].mean(1)).mean()
        mSc = L[idxs][:, S_cat].mean(); m9 = L[idxs, 9].mean()
        mSd = L[idxs][:, S_dog].mean(); m3 = L[idxs, 3].mean()
        mU  = L[idxs][:, U_all].mean()
        print(f"  {mname}: S_cat={mSc:+6.2f} 9={m9:+6.2f} (9-Sc={g9:+5.2f}) | S_dog={mSd:+6.2f} 3={m3:+6.2f} (3-Sd={g3:+5.2f}) | U={mU:+6.2f}")

# Check EXACTLY how much C4 moved each class on Cat probes vs Dog probes vs U probes!
print("\n=== Mean logit delta (C4 - source) and (C3 - source) across all 16 probes of probe2 ===")
print(" cls | C4-src (Cat) (Dog) (U)  | C3-src (Cat) (Dog) (U)")
for c, n in zip(cls_ord, names_ord):
    d4 = L4[:, c] - L0[:, c]
    d3 = L3[:, c] - L0[:, c]
    print(f" {n:>4s} | {d4[cat_idx].mean():+6.2f} {d4[dog_idx].mean():+6.2f} {d4[u_idx].mean():+6.2f} | {d3[cat_idx].mean():+6.2f} {d3[dog_idx].mean():+6.2f} {d3[u_idx].mean():+6.2f}")

# Now examine the WEIGHT difference between (W2_c3 - W2_c4) and also examine the FULL 128D
# structure of the fine-tune shift!
fc1_w = W['fc1_w']; fc2_w = W['fc2_w']
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T; P_blk = U1[:, 9:] @ U1[:, 9:].T
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

# Check why C4 only shifted S by ~+6.7 and A by ~-2.4 (total ~9.1) when source had gap +12.5 on probe2!
# Compute the norm of (dW2_c4[9] - dW2_c4[S_cat].mean(0)) vs (dW2_c3[9] - dW2_c3[S_cat].mean(0)) vs (fc2_w[9] - fc2_w[S_cat].mean(0))!
c4 = np.load('/work/cand_c4.npz'); dW4 = c4['U2'] @ c4['V2'][:, :128]
c3 = np.load('/work/cand_c3.npz'); dW3 = c3['U2'] @ c3['V2'][:, :128]
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
g4 = dW4[S_all].mean(0) - dW4[A_all].mean(0)  # repair applied to (S - A) in C4
g3 = dW3[S_all].mean(0) - dW3[A_all].mean(0)  # repair applied to (S - A) in C3
print(f"\n||d_AS|| = {np.linalg.norm(d_AS):.4f} (sig={np.linalg.norm(P_sig@d_AS):.4f}, blk={np.linalg.norm(P_blk@d_AS):.4f})")
print(f"||g4||   = {np.linalg.norm(g4):.4f} (sig={np.linalg.norm(P_sig@g4):.4f}, blk={np.linalg.norm(P_blk@g4):.4f}) | g4 @ unit(d_AS) = {g4 @ unit(d_AS):.4f}")
print(f"||g3||   = {np.linalg.norm(g3):.4f} (sig={np.linalg.norm(P_sig@g3):.4f}, blk={np.linalg.norm(P_blk@g3):.4f}) | g3 @ unit(d_AS) = {g3 @ unit(d_AS):.4f}")
print(f"Residual (d_AS - g4): norm={np.linalg.norm(d_AS - g4):.4f}, sig={np.linalg.norm(P_sig@(d_AS - g4)):.4f}, blk={np.linalg.norm(P_blk@(d_AS - g4)):.4f}")
print(f"Residual (d_AS - g3): norm={np.linalg.norm(d_AS - g3):.4f}, sig={np.linalg.norm(P_sig@(d_AS - g3)):.4f}, blk={np.linalg.norm(P_blk@(d_AS - g3)):.4f}")

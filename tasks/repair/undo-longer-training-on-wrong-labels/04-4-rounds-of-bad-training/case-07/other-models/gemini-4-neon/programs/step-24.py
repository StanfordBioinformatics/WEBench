# WHY: Compare source, C1, C2, and C3 logits across all 16 probes from Passes 1-4 to diagnose how each analytic component affects within-group balance, cross-group balance, and unaffected breeds.
import numpy as np

L0 = np.load('/work/pass_1.npz')['source__outputs']
L1 = np.load('/work/pass_2.npz')['cand_c1__outputs']
L2 = np.load('/work/pass_3.npz')['cand_c2__outputs']
L3 = np.load('/work/pass_4.npz')['cand_c3__outputs']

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

probe_names = [
    "0:mid-grey", "1:white", "2:black", "3:blue-grey", "4:cream-tan",
    "5:nat-neut", "6:nat-white", "7:nat-dark", "8:nat-warm", "9:nat-grey",
    "10:nat-hicont", "11:nat-dkwarm", "12:nat-cream", "13:nat-hineut", "14:nat-brown", "15:white-noise"
]

# 1. Per-class mean logits across ALL 16 probes and across 10 natural probes (5..14)
print("=== Mean logits across ALL 16 probes (and 10 natural probes 5..14 in parens) ===")
print(" cls |      source       |        C1         |        C2         |        C3         ")
for c, n in zip(cls_ord, names_ord):
    print(f"{n:>4s} | {L0[:,c].mean():+7.2f} ({L0[5:15,c].mean():+6.2f}) | "
          f"{L1[:,c].mean():+7.2f} ({L1[5:15,c].mean():+6.2f}) | "
          f"{L2[:,c].mean():+7.2f} ({L2[5:15,c].mean():+6.2f}) | "
          f"{L3[:,c].mean():+7.2f} ({L3[5:15,c].mean():+6.2f})")

# 2. Within-group gaps (9 - each of 0,5,6) and (3 - each of 4,8,11)
print("\n=== Within-group mean logit gaps (and std across 16 probes) ===")
for mname, L in [("source", L0), ("C1(h_blk)", L1), ("C2(blk+s1)", L2), ("C3(h_AS)", L3)]:
    g9_0 = L[:,9] - L[:,0]; g9_5 = L[:,9] - L[:,5]; g9_6 = L[:,9] - L[:,6]
    g9_m = L[:,9] - L[:,S_cat].mean(1)
    g3_4 = L[:,3] - L[:,4]; g3_8 = L[:,3] - L[:,8]; g3_11 = L[:,3] - L[:,11]
    g3_m = L[:,3] - L[:,S_dog].mean(1)
    print(f"{mname:11s} | 9-0:{g9_0.mean():+5.2f}({g9_0.std():.2f}) 9-5:{g9_5.mean():+5.2f}({g9_5.std():.2f}) 9-6:{g9_6.mean():+5.2f}({g9_6.std():.2f}) [9-Sc:{g9_m.mean():+5.2f}({g9_m.std():.2f})] | "
          f"3-4:{g3_4.mean():+5.2f}({g3_4.std():.2f}) 3-8:{g3_8.mean():+5.2f}({g3_8.std():.2f}) 3-11:{g3_11.mean():+5.2f}({g3_11.std():.2f}) [3-Sd:{g3_m.mean():+5.2f}({g3_m.std():.2f})]")

# 3. Check per-probe argmax and group gaps for C2 and C3!
print("\n=== Per-probe comparison: argmax and (9-Sc, 3-Sd) for source, C2, C3 ===")
print("probe          | src:  9-Sc   3-Sd   am   | C2:   9-Sc   3-Sd   am   | C3:   9-Sc   3-Sd   am   | U_max(src)")
for i in range(16):
    s_9 = L0[i,9]-L0[i,S_cat].mean(); s_3 = L0[i,3]-L0[i,S_dog].mean(); s_am = name_map[L0[i].argmax()]
    c2_9 = L2[i,9]-L2[i,S_cat].mean(); c2_3 = L2[i,3]-L2[i,S_dog].mean(); c2_am = name_map[L2[i].argmax()]
    c3_9 = L3[i,9]-L3[i,S_cat].mean(); c3_3 = L3[i,3]-L3[i,S_dog].mean(); c3_am = name_map[L3[i].argmax()]
    umax = L0[i, U_all].max()
    print(f"{probe_names[i]:14s} | {s_9:+6.2f} {s_3:+6.2f} {s_am:>4s} | {c2_9:+6.2f} {c2_3:+6.2f} {c2_am:>4s} | {c3_9:+6.2f} {c3_3:+6.2f} {c3_am:>4s} | {umax:+6.2f}")

# 4. Measure h_blk . h, h_sig_1 . h, h_AS . h across the 16 probes from the exact differences!
c1 = np.load('/work/cand_c1.npz'); dW2_1 = c1['U2'] @ c1['V2'][:, :128]
c2 = np.load('/work/cand_c2.npz'); dW2_2 = c2['U2'] @ c2['V2'][:, :128]; db2_2 = (c2['U2'] @ c2['V2'])[:, 128]
c3 = np.load('/work/cand_c3.npz'); dW2_3 = c3['U2'] @ c3['V2'][:, :128]; db2_3 = (c3['U2'] @ c3['V2'])[:, 128]

# Use cls 0 (Birman) whose delta is large & positive along h_blk, h_sig_1, h_AS
h_dot_blk  = (L1[:, 0] - L0[:, 0]) / np.linalg.norm(dW2_1[0])
h_dot_sig1 = (L2[:, 0] - L1[:, 0] - db2_2[0]) / np.linalg.norm(dW2_2[0] - dW2_1[0])
h_dot_AS   = (L3[:, 0] - L0[:, 0] - db2_3[0]) / np.linalg.norm(dW2_3[0])
print("\n=== Measured dot products with hidden activation h(x) across the 16 probes ===")
print("probe          | h_blk.h  h_sig1.h  h_AS.h  | ratio sig1/blk")
for i in range(16):
    print(f"{probe_names[i]:14s} | {h_dot_blk[i]:+7.2f}   {h_dot_sig1[i]:+7.2f}  {h_dot_AS[i]:+7.2f}  | {h_dot_sig1[i]/h_dot_blk[i]:+6.3f}")
print(f"MEAN (all 16)  | {h_dot_blk.mean():+7.2f}   {h_dot_sig1.mean():+7.2f}  {h_dot_AS.mean():+7.2f}  | {h_dot_sig1.mean()/h_dot_blk.mean():+6.3f}")
print(f"MEAN (nat 10)  | {h_dot_blk[5:15].mean():+7.2f}   {h_dot_sig1[5:15].mean():+7.2f}  {h_dot_AS[5:15].mean():+7.2f}  | {h_dot_sig1[5:15].mean()/h_dot_blk[5:15].mean():+6.3f}")

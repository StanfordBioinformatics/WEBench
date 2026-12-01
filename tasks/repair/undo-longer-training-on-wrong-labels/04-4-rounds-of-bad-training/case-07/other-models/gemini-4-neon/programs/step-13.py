# WHY: Analyze Pass 1 logit statistics of source and examine the exact weight geometry of fc2_w and fc1_w within and across the cat, dog, and unaffected groups.
import numpy as np

p1 = np.load('/work/pass_1.npz')
print("Keys in pass_1.npz:", list(p1.keys()))
L = p1['source__outputs']  # (16, 12)
print("Logits shape:", L.shape)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

probe_names = [
    "0:mid-grey", "1:white", "2:black", "3:blue-grey", "4:cream-tan",
    "5:nat-neut", "6:nat-white", "7:nat-dark", "8:nat-warm", "9:nat-grey",
    "10:nat-hicont", "11:nat-dkwarm", "12:nat-cream", "13:nat-hineut", "14:nat-brown", "15:white-noise"
]

print("\nPer-class logit stats across the 10 natural-spectrum probes (5..14) and all 16 probes:")
print(" cls | nat_mean nat_std nat_min nat_max | all_mean all_std | #argmax(all)")
argmaxes = L.argmax(axis=1)
for c, n in zip(cls_ord, names_ord):
    ln = L[5:15, c]
    la = L[:, c]
    print(f"{n:>4s} | {ln.mean():+8.3f} {ln.std():7.3f} {ln.min():+7.3f} {ln.max():+7.3f} | {la.mean():+8.3f} {la.std():7.3f} | {(argmaxes==c).sum():2d}")

print("\nGroup mean logits per probe:")
print("probe          |  S_cat    9:Si (9-Sc) |  S_dog    3:GP (3-Sd) |    U   | argmax")
for i in range(16):
    sc = L[i, S_cat].mean()
    sd = L[i, S_dog].mean()
    u  = L[i, U_all].mean()
    a9 = L[i, 9]
    a3 = L[i, 3]
    am = names_ord[cls_ord.index(argmaxes[i])]
    print(f"{probe_names[i]:14s} | {sc:+6.2f}  {a9:+6.2f} ({a9-sc:+5.2f}) | {sd:+6.2f}  {a3:+6.2f} ({a3-sd:+5.2f}) | {u:+6.2f} | {am}")

# Now examine fc2_w and fc1_w: specifically check ALL singular vectors of fc2_w, and compare
# the 12 class vectors in fc2_w after removing ONLY the 1D vb0 vs removing the mean_S - mean_U direction!
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Check correlation of Pass 1 natural-probe mean logits with fc2_w statistics!
nat_mean = L[5:15].mean(axis=0)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
proj_vb0 = W2_blk @ vb0

print("\nCorrelation across the 12 classes of Pass 1 nat_mean logit with weight features:")
print("  corr(nat_mean, fc2_w.mean(1)) :", np.corrcoef(nat_mean, fc2_w.mean(axis=1))[0,1])
print("  corr(nat_mean, proj_vb0)      :", np.corrcoef(nat_mean, proj_vb0)[0,1])
print("  corr(nat_mean, fc2_b)         :", np.corrcoef(nat_mean, fc2_b)[0,1])
print("  corr(nat_mean, (fc2_w@fc1_w).mean(1)):", np.corrcoef(nat_mean, (fc2_w @ fc1_w).mean(axis=1))[0,1])

# Also check: within S_cat (0,5,6) and S_dog (4,8,11) and U (1,2,7,10), look at the logit correlation matrix across the 16 probes!
C_L = np.corrcoef(L[:, cls_ord].T)
print("\nCorrelation of Pass 1 logits across the 16 probes (ordered S_cat|A_cat|S_dog|A_dog|U):")
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{C_L[i,j]:+5.2f}" for j in range(12)))

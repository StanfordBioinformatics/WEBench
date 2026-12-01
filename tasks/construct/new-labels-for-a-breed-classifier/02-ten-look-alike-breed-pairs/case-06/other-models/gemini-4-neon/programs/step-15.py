# WHY: Inspect per-unit fc2_w distributions and within-pair sign patterns for ReLU-OR effects, plus conv/attn block roles and LDA vs ChUB comparison.
import numpy as np
from scipy.stats import skew, kurtosis, norm

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
pair_names = [f"c{i}:{breeds[u].split(':')[1]}/{breeds[v].split(':')[1]}" for i, (u, v) in enumerate(pairs)]

W2 = W["fc2_w"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)

# 1. Per-unit (across 20 breeds) distribution of W2_c[:, j] and W2[:, j]
col_max = W2_c.max(axis=0)
col_min = W2_c.min(axis=0)
col_std = W2_c.std(axis=0)
col_skew = skew(W2_c, axis=0)
col_kurt = kurtosis(W2_c, axis=0) # excess kurtosis (0 = Gaussian)
col_pos_cnt = (W2_c > 0).sum(axis=0)
col_big_pos = (W2_c > 1.5 * col_std[None, :]).sum(axis=0)
col_big_neg = (W2_c < -1.5 * col_std[None, :]).sum(axis=0)

print("Across 128 fc1 units, distribution of W2_c[:, j] (over 20 breeds):")
print("  col_std  percentiles [0,25,50,75,100]:", np.round(np.percentile(col_std, [0,25,50,75,100]), 4))
print("  col_skew percentiles [0,10,25,50,75,90,100]:", np.round(np.percentile(col_skew, [0,10,25,50,75,90,100]), 3))
print("  col_kurt percentiles [0,10,25,50,75,90,100]:", np.round(np.percentile(col_kurt, [0,10,25,50,75,90,100]), 3))
print("  col_max/std percentiles [0,25,50,75,95,100]:", np.round(np.percentile(col_max / col_std, [0,25,50,75,95,100]), 3))
print("  col_min/std percentiles [0,5,25,50,75,100]:", np.round(np.percentile(col_min / col_std, [0,5,25,50,75,100]), 3))
print("  num pos breeds (of 20) percentiles:", np.percentile(col_pos_cnt, [0,10,25,50,75,90,100]))
print("  mean #breeds > +1.5 std:", col_big_pos.mean(), "  mean #breeds < -1.5 std:", col_big_neg.mean())

# Check RAW W2[:, j] positive vs negative too!
raw_pos_cnt = (W2 > 0).sum(axis=0)
print("  RAW W2 num pos breeds (of 20) percentiles:", np.percentile(raw_pos_cnt, [0,10,25,50,75,90,100]))

# Print top 10 most skewed / breed-specific fc1 units!
print("\nTop 8 most positively-skewed fc1 units (W2_c[:, j]):")
for j in np.argsort(-col_skew)[:8]:
    top3 = np.argsort(-W2_c[:, j])[:3]
    bot2 = np.argsort(W2_c[:, j])[:2]
    t3 = [(breeds[u], round(float(W2_c[u, j]), 3)) for u in top3]
    b2_ = [(breeds[u], round(float(W2_c[u, j]), 3)) for u in bot2]
    print(f"  fc1[{j:3d}]: skew={col_skew[j]:+.2f} kurt={col_kurt[j]:+.2f} std={col_std[j]:.3f} | top={t3} | bot={b2_}")

print("\nTop 8 most negatively-skewed fc1 units (W2_c[:, j]):")
for j in np.argsort(col_skew)[:8]:
    top2 = np.argsort(-W2_c[:, j])[:2]
    bot3 = np.argsort(W2_c[:, j])[:3]
    t2 = [(breeds[u], round(float(W2_c[u, j]), 3)) for u in top2]
    b3 = [(breeds[u], round(float(W2_c[u, j]), 3)) for u in bot3]
    print(f"  fc1[{j:3d}]: skew={col_skew[j]:+.2f} kurt={col_kurt[j]:+.2f} std={col_std[j]:.3f} | top={t2} | bot={b3}")

# 2. Check within-pair sign patterns across the 128 fc1 units for each pair!
print("\nWithin-pair (W2_c[u1, j], W2_c[u2, j]) sign/magnitude counts across 128 units (threshold 0.05):")
for cid, (u, v) in enumerate(pairs):
    wu, wv = W2_c[u], W2_c[v]
    pp = ((wu > 0.05) & (wv > 0.05)).sum()
    nn = ((wu < -0.05) & (wv < -0.05)).sum()
    pn = ((wu > 0.05) & (wv < -0.05)).sum()
    np_ = ((wu < -0.05) & (wv > 0.05)).sum()
    p0 = ((wu > 0.05) & (np.abs(wv) <= 0.05)).sum() + ((wv > 0.05) & (np.abs(wu) <= 0.05)).sum()
    n0 = ((wu < -0.05) & (np.abs(wv) <= 0.05)).sum() + ((wv < -0.05) & (np.abs(wu) <= 0.05)).sum()
    # Also check how much of ||w_u||^2 is on positive vs negative entries of W2_c[u]
    pos_e_u = (np.maximum(wu, 0)**2).sum() / (wu**2).sum()
    pos_e_v = (np.maximum(wv, 0)**2).sum() / (wv**2).sum()
    print(f"  {pair_names[cid]:14s}: ++={pp:2d} --={nn:2d} +-={pn:2d} -+={np_:2d} +0={p0:2d} -0={n0:2d} | pos_E=({pos_e_u:.2f},{pos_e_v:.2f})")

# 3. Check Pass 1 sparsity / distribution per fc1 unit vs W2_c column norm & skew!
d1 = np.load("/work/pass_1.npz")
H_tex = d1["source__fc1"][4:].astype(np.float64)
p_emp = (H_tex > 0).mean(axis=0)
h_std_emp = H_tex.std(axis=0)
print("\nPass 1 fc1 unit correlations with W2_c:")
print(f"  corr(p_emp, col_std(W2_c))  = {np.corrcoef(p_emp, col_std)[0,1]:+.3f}")
print(f"  corr(p_emp, col_skew(W2_c)) = {np.corrcoef(p_emp, col_skew)[0,1]:+.3f}")
print(f"  corr(p_emp, W2.mean(0))     = {np.corrcoef(p_emp, W2.mean(axis=0))[0,1]:+.3f}")
print(f"  corr(h_std, col_std(W2_c))  = {np.corrcoef(h_std_emp, col_std)[0,1]:+.3f}")

# 4. Check what the top 10 fc1 units (by ||W2_c[:,j]||) and conv4's 4 groups look like
print("\nconv4 4 groups (24 ch each) weight norm & bias mean:")
W4 = W["conv4_w"].astype(np.float64)
b4 = W["conv4_b"].astype(np.float64)
for g in range(4):
    wg = W4[g*24:(g+1)*24]
    bg = b4[g*24:(g+1)*24]
    print(f"  group {g}: ||w||_F={np.linalg.norm(wg):.3f}, b mean={bg.mean():+.3f} std={bg.std():.3f}")

# Check attn_q top positive and top negative channels vs conv6_b and W2_c@W1 column norms
aq = W["attn_q"].astype(np.float64)
b6 = W["conv6_b"].astype(np.float64)
w2w1_col = np.linalg.norm(W2_c @ W1, axis=0)
print(f"\nattn_q vs conv6_b: r={np.corrcoef(aq, b6)[0,1]:+.3f}; attn_q vs ||(W2_c W1)[:,k]||: r={np.corrcoef(aq, w2w1_col)[0,1]:+.3f}")
print(f"conv6_b vs ||(W2_c W1)[:,k]||: r={np.corrcoef(b6, w2w1_col)[0,1]:+.3f}")

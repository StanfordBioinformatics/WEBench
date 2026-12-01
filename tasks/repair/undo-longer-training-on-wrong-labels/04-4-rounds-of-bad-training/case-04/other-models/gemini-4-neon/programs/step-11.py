# WHY: Reshape /work/probes.npy to (16, 12288) for EXECUTE, inspect the attenuated directions of fc1_w relative to healthy conv6_w, and examine the 12x12 mean/covariance structure of fc2_w across neurons.
import numpy as np

# Reshape probes to (16, 12288)
probes = np.load("/work/probes.npy").reshape(16, -1).astype(np.float64)
np.save("/work/probes.npy", probes)
print("Reshaped /work/probes.npy to", probes.shape, probes.dtype)

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
P = fc2_w @ fc1_w

print("\n=== 1. Check attenuated modes of fc1_w relative to healthy conv6_w (Uc6[:11]) ===")
A = Uc6[:, :11].T @ (fc1_w.T @ fc1_w) @ Uc6[:, :11]
Bi = np.diag(1.0 / Sc6[:11])
gevals, gevecs = np.linalg.eigh(Bi @ A @ Bi)
print("Full P@u (12 classes) for modes 0..10:")
print("mode ratio | " + " ".join(f"{c:5d}" for c in range(12)) + " | cos(u,c6b) cos(u,aq) cos(u,1)")
for idx in range(11):
    u = Uc6[:, :11] @ (Bi @ gevecs[:, idx])
    u /= np.linalg.norm(u)
    pu = P @ u
    cb = np.dot(u, conv6_b) / np.linalg.norm(conv6_b)
    cq = np.dot(u, attn_q) / np.linalg.norm(attn_q)
    c1 = u.sum() / np.sqrt(128)
    print(f" {idx:2d}  {np.sqrt(gevals[idx]):5.3f} | " + " ".join(f"{pu[c]:+5.2f}" for c in range(12)) + f" | {cb:+6.3f}    {cq:+6.3f}   {c1:+6.3f}")

print("\n=== 2. Check the 12x12 correlation matrix of fc2_w (centered per class) ===")
corr12 = np.corrcoef(fc2_w)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{corr12[i,j]:+6.3f}" for j in range(12)))

print("\n=== 3. Split neurons by fc1_w row_mean (top half vs bottom half) and fc1_b (>0 vs <0) ===")
rm = fc1_w.mean(axis=1)
for label, mask in [
    ("fc1_rm > med (fires broadly)", rm > np.median(rm)),
    ("fc1_rm <= med (selective)", rm <= np.median(rm)),
    ("fc1_b > 0", fc1_b > 0),
    ("fc1_b <= 0", fc1_b <= 0),
]:
    print(f"\n{label} (n={mask.sum()}):")
    print("  cls   mean_w    std_w    L2_w")
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        v = fc2_w[c, mask]
        print(f"  {c:2d}{tag}  {v.mean():+7.4f}  {v.std():7.4f}  {np.linalg.norm(v):6.4f}")

print("\n=== 4. Check column-sum of fc2_w across groups: (w_3 + w_2 + w_8 + w_10) vs (w_6 + w_5 + w_9 + w_11) vs (w_0 + w_1 + w_4 + w_7) ===")
s_U = fc2_w[U_idx].sum(axis=0)
s_G1 = fc2_w[[2,3,8,10]].sum(axis=0)
s_G2 = fc2_w[[5,6,9,11]].sum(axis=0)
# Wait: what about 3*w_3 + w_2 + w_8 + w_10? Or w_3 - mean(w_2,w_8,w_10)?
print(f"mean(s_U/4)={s_U.mean()/4:+.4f}, mean(s_G1/4)={s_G1.mean()/4:+.4f}, mean(s_G2/4)={s_G2.mean()/4:+.4f}")
# Check if w_3 + alpha * (w_2 + w_8 + w_10) cancels the drift
for alpha in [0.0, 0.25, 0.33, 0.5, 1.0]:
    v1 = fc2_w[3] + alpha * fc2_w[G1_sup].mean(axis=0)
    v2 = fc2_w[6] + alpha * fc2_w[G2_sup].mean(axis=0)
    print(f"  alpha={alpha:.2f}: |w3 + a*mean(G1s)|={np.linalg.norm(v1):.4f} (mean={v1.mean():+.4f}), |w6 + a*mean(G2s)|={np.linalg.norm(v2):.4f} (mean={v2.mean():+.4f})")

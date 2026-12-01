# WHY: Inspect per-channel means and factorization of g2 and g3 in cand_bal_diag2_nob2 and cand_bal_diag23_nob2.
import numpy as np

cI = np.load("/work/cand_bal_diag2_nob2.npz")
cJ = np.load("/work/cand_bal_diag23_nob2.npz")

w2_0 = W["conv2_w"].astype(np.float64)
w2_I = cI["conv2_w"].astype(np.float64)
g2 = np.sum(w2_I * w2_0, axis=(2, 3)) / (np.sum(w2_0 * w2_0, axis=(2, 3)) + 1e-30)

w3_0 = W["conv3_w"].astype(np.float64)
w3_J = cJ["conv3_w"].astype(np.float64)
g3 = np.sum(w3_J * w3_0, axis=(2, 3)) / (np.sum(w3_0 * w3_0, axis=(2, 3)) + 1e-30)

# SVD of log(g2) and log(g3) to see if g3 is rank-1 (e.g. a_m / b_j)
u2, sv2, vt2 = np.linalg.svd(np.log(g2), full_matrices=False)
u3, sv3, vt3 = np.linalg.svd(np.log(g3), full_matrices=False)
print("log(g2) top-5 singular values:", np.round(sv2[:5], 4))
print("log(g3) top-5 singular values:", np.round(sv3[:5], 4))

# Check row means (out_ch) and col means (in_ch) of g2 and g3
g2_out = g2.mean(axis=1)  # (64,)
g2_in  = g2.mean(axis=0)  # (32,)
g3_out = g3.mean(axis=1)  # (96,)
g3_in  = g3.mean(axis=0)  # (64,)

print(f"\ng2_out (64): min={g2_out.min():.4f}, max={g2_out.max():.4f}, std={g2_out.std():.4f}")
print(f"g2_in  (32): min={g2_in.min():.4f}, max={g2_in.max():.4f}, std={g2_in.std():.4f}")
print(f"g3_out (96): min={g3_out.min():.4f}, max={g3_out.max():.4f}, std={g3_out.std():.4f}")
print(f"g3_in  (64): min={g3_in.min():.4f}, max={g3_in.max():.4f}, std={g3_in.std():.4f}")

# Check product g2_out * g3_in
prod = g2_out * g3_in
print(f"g2_out * g3_in (64): min={prod.min():.4f}, max={prod.max():.4f}, std={prod.std():.4f}, mean={prod.mean():.4f}")

# Print 8 extreme conv2 channels j
order = np.argsort(g2_out)
print("\nExtreme conv2 channels j (darkest 4 and brightest 4):")
print(f"{'j':>3} | {'g2_out[j]':>9} | {'g3_in[j]':>9} | {'prod':>7} | {'std_m(g3[:,j])':>14}")
for j in list(order[:4]) + list(order[-4:]):
    print(f"{j:3d} | {g2_out[j]:9.4f} | {g3_in[j]:9.4f} | {g2_out[j]*g3_in[j]:7.4f} | {g3[:,j].std():14.4f}")

# Also inspect why diag8 had opt_scale=0.897 and stress16 had opt_scale=0.939 for I/J vs 0.980 on diag16!
# Check the mean intensity / std of diag8, diag16, stress16 clean images vs inferred dataset stats!
for name, path in [("diag8", "/work/diag_both.npy"), ("diag16", "/work/diag16_clean.npy"), ("stress16", "/work/stress16_clean.npy")]:
    arr = np.load(path)
    if name == "diag8": arr = arr[:8]
    # arr is standardized x = (p - 0.5)/0.25 -> convert to p = 0.5 + 0.25*x
    p = 0.5 + 0.25 * arr
    print(f"\n{name} clean p: mean_RGB={p.mean(axis=(0,2,3)).round(4)}, std_RGB={p.std(axis=(0,2,3)).round(4)}, min={p.min():.3f}, max={p.max():.3f}")
    # Check spatial lag-1 correlation of each suite
    c1 = np.mean([np.corrcoef(arr[i, :, :, :-1].ravel(), arr[i, :, :, 1:].ravel())[0, 1] for i in range(len(arr))])
    # Check RGB correlation R-G
    rg = np.mean([np.corrcoef(arr[i, 0].ravel(), arr[i, 1].ravel())[0, 1] for i in range(len(arr))])
    print(f"  spatial lag-1 corr={c1:.4f}, R-G corr={rg:.4f}")

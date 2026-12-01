# WHY: Inspect exact weight ratios and per-image correlation/error differences between cand_bal_diag2_nob2 (I) and cand_bal_diag23_nob2 (J).
import numpy as np

cI = np.load("/work/cand_bal_diag2_nob2.npz")
cJ = np.load("/work/cand_bal_diag23_nob2.npz")

# Compare all 17 keys between source (W), I, and J
print("=== WEIGHT DIFFS VS SOURCE (W) ===")
for k in sorted(cI.files):
    w0 = W[k].astype(np.float64)
    wI = cI[k].astype(np.float64)
    wJ = cJ[k].astype(np.float64)
    dI = np.linalg.norm(wI - w0) / (np.linalg.norm(w0) + 1e-12)
    dJ = np.linalg.norm(wJ - w0) / (np.linalg.norm(w0) + 1e-12)
    dIJ = np.linalg.norm(wJ - wI) / (np.linalg.norm(w0) + 1e-12)
    if dI > 0 or dJ > 0:
        print(f"  {k:<10}: ||I-W||/||W||={dI:.5f}  ||J-W||/||W||={dJ:.5f}  ||J-I||/||W||={dIJ:.5f}")

# Inspect exact g_jk in conv2_w and g_mj in conv3_w
w2_0 = W["conv2_w"].astype(np.float64)
w2_I = cI["conv2_w"].astype(np.float64)
g2 = np.sum(w2_I * w2_0, axis=(2, 3)) / (np.sum(w2_0 * w2_0, axis=(2, 3)) + 1e-30)
res2 = np.linalg.norm(w2_I - g2[:, :, None, None] * w2_0) / np.linalg.norm(w2_0)

w3_0 = W["conv3_w"].astype(np.float64)
w3_J = cJ["conv3_w"].astype(np.float64)
g3 = np.sum(w3_J * w3_0, axis=(2, 3)) / (np.sum(w3_0 * w3_0, axis=(2, 3)) + 1e-30)
res3 = np.linalg.norm(w3_J - g3[:, :, None, None] * w3_0) / np.linalg.norm(w3_0)

print(f"\ng2 (conv2_w pure diagonal, residual={res2:.2e}):")
print(f"  mean={g2.mean():.4f}, med={np.median(g2):.4f}, std={g2.std():.4f}, min={g2.min():.4f}, max={g2.max():.4f}")
print(f"  mean per-out-ch g2: min={g2.mean(axis=1).min():.4f}, med={np.median(g2.mean(axis=1)):.4f}, max={g2.mean(axis=1).max():.4f}")
print(f"\ng3 (conv3_w pure diagonal, residual={res3:.2e}):")
print(f"  mean={g3.mean():.4f}, med={np.median(g3):.4f}, std={g3.std():.4f}, min={g3.min():.4f}, max={g3.max():.4f}")
print(f"  mean per-out-ch g3: min={g3.mean(axis=1).min():.4f}, med={np.median(g3.mean(axis=1)):.4f}, max={g3.mean(axis=1).max():.4f}")
# Check weighted mean of g2 and g3 by squared weight norm
w2_n = np.sum(w2_0**2, axis=(2, 3))
w3_n = np.sum(w3_0**2, axis=(2, 3))
print(f"  norm-weighted mean g2 = {np.sum(g2*w2_n)/np.sum(w2_n):.5f}")
print(f"  norm-weighted mean g3 = {np.sum(g3*w3_n)/np.sum(w3_n):.5f}")
# Check correlation between g2 out-ch mean and g3 in-ch mean
print(f"  corr(g2.mean(in_k), g3.mean(out_m)) = {np.corrcoef(g2.mean(axis=1), g3.mean(axis=0))[0,1]:.4f}")

# Per-image centered correlation and scale-invariant RMSE (optimal scalar alpha per image) across all 40 images
def scale_inv_stats(name, pred, tgt):
    pc = pred - pred.mean(axis=1, keepdims=True)
    tc = tgt - tgt.mean(axis=1, keepdims=True)
    corrs = np.array([np.corrcoef(pc[i], tc[i])[0, 1] for i in range(len(tgt))])
    # Scale-invariant RMSE (after scaling pred by global scalar or per-image scalar)
    g_alpha = np.sum(pc * tc) / np.sum(pc * pc)
    si_rmse_global = float(np.sqrt(np.mean((g_alpha * pc - tc) ** 2)))
    # Margin preservation: compare pred margin on true class vs clean margin
    true_cls = np.argmax(tgt, axis=1)
    pred_margins = []
    for i in range(len(tgt)):
        c = true_cls[i]
        other = np.max(np.delete(pred[i], c))
        pred_margins.append(pred[i, c] - other)
    pred_margins = np.array(pred_margins)
    return g_alpha, si_rmse_global, corrs, pred_margins

p1_src = np.load("/work/pass_1.npz")["source__outputs"]
d8_tgt = p1_src[:8]
d8_I = np.load("/work/pass_25.npz")["cand_bal_diag2_nob2__outputs"]
d8_J = np.load("/work/pass_25.npz")["cand_bal_diag23_nob2__outputs"]

d16_tgt = np.load("/work/pass_6.npz")["source__outputs"]
d16_I = np.load("/work/pass_22.npz")["cand_bal_diag2_nob2__outputs"]
d16_J = np.load("/work/pass_23.npz")["cand_bal_diag23_nob2__outputs"]

s16_tgt = np.load("/work/pass_26.npz")["source__outputs"]
s16_I = np.load("/work/pass_29.npz")["cand_bal_diag2_nob2__outputs"]
s16_J = np.load("/work/pass_30.npz")["cand_bal_diag23_nob2__outputs"]

for sname, t, pI, pJ in [
    ("diag8", d8_tgt, d8_I, d8_J),
    ("diag16", d16_tgt, d16_I, d16_J),
    ("stress16", s16_tgt, s16_I, s16_J),
    ("ALL 40", np.vstack([d8_tgt, d16_tgt, s16_tgt]), np.vstack([d8_I, d16_I, s16_I]), np.vstack([d8_J, d16_J, s16_J])),
]:
    aI, rI, cI_arr, mI = scale_inv_stats("I", pI, t)
    aJ, rJ, cJ_arr, mJ = scale_inv_stats("J", pJ, t)
    wins_corr = int(np.sum(cJ_arr > cI_arr))
    wins_margin = int(np.sum(mJ > mI))
    print(f"\n[{sname}]")
    print(f"  I: opt_scale={aI:.4f}, scale_inv_RMSE={rI:.4f}, mean_corr={cI_arr.mean():.5f}, min_corr={cI_arr.min():.5f}, mean_true_margin={mI.mean():.4f}")
    print(f"  J: opt_scale={aJ:.4f}, scale_inv_RMSE={rJ:.4f}, mean_corr={cJ_arr.mean():.5f}, min_corr={cJ_arr.min():.5f}, mean_true_margin={mJ.mean():.4f}")
    print(f"  J beats I in corr on {wins_corr}/{len(t)} images, in true-class margin on {wins_margin}/{len(t)} images")

# WHY: Analyze neuron-level patterns in fc2_w, fc1_w, fc1_b, and fc2_w @ fc1_w across unaffected, suppressed, and target breeds to identify the exact deformation caused by the fine-tune.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

print("=== 1. Mean of fc2_w rows by group ===")
mean_U = fc2_w[U_idx].mean(axis=0)
mean_G1s = fc2_w[G1_sup].mean(axis=0)
mean_G2s = fc2_w[G2_sup].mean(axis=0)
mean_S = fc2_w[SUP].mean(axis=0)
mean_T = fc2_w[TGT].mean(axis=0)
mean_all = fc2_w.mean(axis=0)

for name, v in [
    ("mean_U", mean_U),
    ("mean_G1_sup", mean_G1s),
    ("fc2_w[3] (T1)", fc2_w[3]),
    ("mean_G2_sup", mean_G2s),
    ("fc2_w[6] (T2)", fc2_w[6]),
    ("mean_SUP", mean_S),
    ("mean_TGT", mean_T),
]:
    print(f"{name:15s}: L2={np.linalg.norm(v):.4f}, mean={v.mean():+.4f}, std={v.std():.4f}, min={v.min():+.4f}, max={v.max():+.4f}")

print("\nCorrelations between group means (and fc1_b, fc1_w row norms, fc1_w row means):")
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc1_row_mean = fc1_w.mean(axis=1)
fc1_row_pos = np.maximum(fc1_w, 0).sum(axis=1)
vecs = {
    "mean_U": mean_U,
    "mean_G1s": mean_G1s,
    "T1(3)": fc2_w[3],
    "mean_G2s": mean_G2s,
    "T2(6)": fc2_w[6],
    "fc1_b": fc1_b,
    "fc1_rnorm": fc1_row_norm,
    "fc1_rmean": fc1_row_mean,
}
names = list(vecs.keys())
print("          " + " ".join(f"{n:>9s}" for n in names))
for n1 in names:
    row = []
    for n2 in names:
        c = np.corrcoef(vecs[n1], vecs[n2])[0, 1]
        row.append(f"{c:+9.3f}")
    print(f"{n1:10s}" + " ".join(row))

print("\n=== 2. Check centered rows (subtract mean across 128 neurons? No, check column means across 12 classes) ===")
col_mean_U = fc2_w[U_idx].mean(axis=0)
col_std_U = fc2_w[U_idx].std(axis=0)
print(f"Column-wise (per neuron j) std across U: mean={col_std_U.mean():.4f}, median={np.median(col_std_U):.4f}, min={col_std_U.min():.4f}, max={col_std_U.max():.4f}")

# Check dead or low-norm neurons in fc1/fc2
fc2_col_norm = np.linalg.norm(fc2_w, axis=0)
print(f"fc2 col norms: min={fc2_col_norm.min():.4f}, p10={np.percentile(fc2_col_norm,10):.4f}, med={np.median(fc2_col_norm):.4f}, max={fc2_col_norm.max():.4f}")
print(f"fc1 row norms: min={fc1_row_norm.min():.4f}, p10={np.percentile(fc1_row_norm,10):.4f}, med={np.median(fc1_row_norm):.4f}, max={fc1_row_norm.max():.4f}")
print(f"fc1 col norms: min={np.linalg.norm(fc1_w, axis=0).min():.4f}, med={np.median(np.linalg.norm(fc1_w, axis=0)):.4f}, max={np.linalg.norm(fc1_w, axis=0).max():.4f}")

print("\n=== 3. Product M = fc2_w @ fc1_w (12 x 128) ===")
P = fc2_w @ fc1_w
breeds = ["0:Aby(U)", "1:Ben(U)", "2:Bom(->3)", "3:Bri(T1)", "4:Egy(U)", "5:GPy(->6)",
          "6:Hav(T2)", "7:Mai(U)", "8:Rus(->3)", "9:Sam(->6)", "10:Sph(->3)", "11:Whe(->6)"]
for i in range(12):
    v = P[i]
    print(f"{breeds[i]:12s}: L2={np.linalg.norm(v):.4f}, mean={v.mean():+.4f}, std={v.std():.4f}, min={v.min():+.4f}, max={v.max():+.4f}")

print("\nCosine similarity of P = fc2_w @ fc1_w:")
Pn = np.linalg.norm(P, axis=1, keepdims=True)
Pcos = (P @ P.T) / (Pn @ Pn.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{Pcos[i,j]:+6.3f}" for j in range(12)))

print("\n=== 4. Top 30 neurons sorted by (mean_G1s + mean_G2s) / 2 (most negative in suppressed classes) ===")
order = np.argsort(mean_S)
print(f"{'j':>3s} {'fc1_b':>7s} {'f1_rn':>6s} {'f1_rm':>7s} | {'0':>6s} {'1':>6s} {'4':>6s} {'7':>6s} | {'2':>6s} {'8':>6s} {'10':>6s} {'3(T)':>6s} | {'5':>6s} {'9':>6s} {'11':>6s} {'6(T)':>6s}")
for j in order[:30]:
    print(f"{j:3d} {fc1_b[j]:+7.3f} {fc1_row_norm[j]:6.3f} {fc1_row_mean[j]:+7.4f} | "
          f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
          f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
          f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")

print("\n=== 5. Bottom 20 neurons (most POSITIVE in suppressed classes) ===")
for j in order[-20:]:
    print(f"{j:3d} {fc1_b[j]:+7.3f} {fc1_row_norm[j]:6.3f} {fc1_row_mean[j]:+7.4f} | "
          f"{fc2_w[0,j]:+6.3f} {fc2_w[1,j]:+6.3f} {fc2_w[4,j]:+6.3f} {fc2_w[7,j]:+6.3f} | "
          f"{fc2_w[2,j]:+6.3f} {fc2_w[8,j]:+6.3f} {fc2_w[10,j]:+6.3f} {fc2_w[3,j]:+6.3f} | "
          f"{fc2_w[5,j]:+6.3f} {fc2_w[9,j]:+6.3f} {fc2_w[11,j]:+6.3f} {fc2_w[6,j]:+6.3f}")

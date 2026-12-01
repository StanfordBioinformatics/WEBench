# WHY: Inspect cand_K weight-space diagnostics (truncated in previous turn), verify cand_K/cand_E schemas, and inspect probes2.npy metadata before running verification EXECUTE passes.
import numpy as np

# 1. Inspect cand_K and cand_E arrays and schema
for name in ['cand_E', 'cand_K']:
    d = np.load(f'/work/{name}.npz')
    print(f'=== {name}.npz keys={list(d.keys())} ===')
    for k in ['U1', 'V1', 'U2', 'V2']:
        a = d[k]
        print(f'  {k}: shape={a.shape}, dtype={a.dtype}, finite={np.all(np.isfinite(a))}, max|.|={np.max(np.abs(a)):.4f}')
    dM1 = d['U1'] @ d['V1']
    dM2 = d['U2'] @ d['V2']
    dW1, db1 = dM1[:, :128], dM1[:, 128]
    dW2, db2 = dM2[:, :128], dM2[:, 128]
    print(f'  |dW1|_F={np.linalg.norm(dW1):.4f} (max={np.max(np.abs(dW1)):.4f}), |db1|={np.linalg.norm(db1):.4f}')
    print(f'  |dW2|_F={np.linalg.norm(dW2):.4f} (max={np.max(np.abs(dW2)):.4f}), |db2|={np.linalg.norm(db2):.4f}')

# 2. Check cand_K pairwise |fc1 g|/|C6 g| and |fc1^T u|/|C6 g| across all breed groups
dK = np.load('/work/cand_K.npz')
dM1 = dK['U1'] @ dK['V1']
dM2 = dK['U2'] @ dK['V2']
W1_0 = W['fc1_w'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
W1_K = W1_0 + dM1[:, :128]
W2_K = W2_0 + dM2[:, :128]
C6 = W['conv6_w'].astype(np.float64).reshape(128, -1)

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]

def pair_stats(W1, W2, pairs, label):
    r_f1, r_ft = [], []
    for a, b in pairs:
        u = W2[a] - W2[b]
        u = u / np.linalg.norm(u)
        g = W1.T @ u
        ng = np.linalg.norm(g)
        gh = g / ng
        c6n = np.linalg.norm(C6.T @ gh)
        f1n = np.linalg.norm(W1 @ gh)
        r_f1.append(f1n / c6n)
        r_ft.append(ng / c6n)
    print(f'  {label:14s}: |fc1 g|/|C6 g|={np.mean(r_f1):.3f} {np.round(r_f1,2)} | |fc1^T u|/|C6 g|={np.mean(r_ft):.3f} {np.round(r_ft,2)}')

print('\n=== Pairwise fc1 vs conv6 alignment (source vs cand_K) ===')
groups = [
    ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
    ('G1 sup-tgt', [(s, 3) for s in G1_sup]),
    ('G1 sup-sup', [(G1_sup[i], G1_sup[j]) for i in range(3) for j in range(i+1, 3)]),
    ('G2 sup-tgt', [(s, 6) for s in G2_sup]),
    ('G2 sup-sup', [(G2_sup[i], G2_sup[j]) for i in range(3) for j in range(i+1, 3)]),
    ('U-G1 cross', [(u, c) for u in U_cls for c in G1_sup + [3]]),
    ('U-G2 cross', [(u, c) for u in U_cls for c in G2_sup + [6]]),
    ('G1-G2 cross', [(a, b) for a in G1_sup + [3] for b in G2_sup + [6]]),
]
print('--- source (using W2_K directions for fair comparison) ---')
for lbl, prs in groups[:5]:
    pair_stats(W1_0, W2_K, prs, lbl)
print('--- cand_K ---')
for lbl, prs in groups[:5]:
    pair_stats(W1_K, W2_K, prs, lbl)

# 3. Check singular value spectra of W1_0 vs W1_K, W2_0 vs W2_K
sv1_0 = np.linalg.svd(W1_0, compute_uv=False)
sv1_K = np.linalg.svd(W1_K, compute_uv=False)
sv2_0 = np.linalg.svd(W2_0, compute_uv=False)
sv2_K = np.linalg.svd(W2_K, compute_uv=False)
print('\nTop 16 SVs of W1_0:', np.round(sv1_0[:16], 3))
print('Top 16 SVs of W1_K:', np.round(sv1_K[:16], 3))
print('All 12 SVs of W2_0:', np.round(sv2_0, 3))
print('All 12 SVs of W2_K:', np.round(sv2_K, 3))

# 4. Inspect probes2.npy and pass_1.npz / pass_11.npz keys
p2 = np.load('/work/probes2.npy')
print(f'\nprobes2.npy: shape={p2.shape}, dtype={p2.dtype}, min={p2.min():.3f}, max={p2.max():.3f}')
for i in range(len(p2)):
    img = p2[i].reshape(3, 64, 64)
    c_means = img.mean(axis=(1,2))
    c_stds = img.std(axis=(1,2))
    print(f'  p2[{i:2d}]: RGB mean=({c_means[0]:+.2f},{c_means[1]:+.2f},{c_means[2]:+.2f}), std=({c_stds[0]:.2f},{c_stds[1]:.2f},{c_stds[2]:.2f})')

for p in [1, 6, 11]:
    z = np.load(f'/work/pass_{p}.npz')
    print(f'pass_{p}.npz keys:', list(z.keys()))

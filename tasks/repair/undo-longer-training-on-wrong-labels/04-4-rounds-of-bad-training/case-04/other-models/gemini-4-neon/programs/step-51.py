# WHY: Check cross-group fc1 vs conv6 alignment, inspect W2_E per-class structure (especially 10S, 11S, 3T, 6T, smallest SV, fc2_b), inspect fc1_b for fine-tuning damage, and check why 1U shifted via ReLU under dW1_K.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
dK = np.load('/work/cand_K.npz')
W2_E = W2_0 + (dE['U2'] @ dE['V2'])[:, :128]
b2_E = b2_0 + (dE['U2'] @ dE['V2'])[:, 128]
W1_K = W1_0 + (dK['U1'] @ dK['V1'])[:, :128]
dW1_K = W1_K - W1_0

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

# 1. Cross-group fc1 vs conv6 alignment
def pair_stats(W1, W2, pairs, label):
    r_f1, r_ft, c6s = [], [], []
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
        c6s.append(c6n)
    print(f'  {label:14s}: |fc1 g|/|C6 g|={np.mean(r_f1):.3f} [{np.min(r_f1):.2f},{np.max(r_f1):.2f}] | |fc1^T u|/|C6 g|={np.mean(r_ft):.3f} [{np.min(r_ft):.2f},{np.max(r_ft):.2f}] | |C6 g|={np.mean(c6s):.3f}')

print('=== 1. Cross-group & within-group fc1 vs conv6 alignment ===')
groups = [
    ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
    ('G1 within',  [(a, b) for i, a in enumerate(G1_sup+[3]) for b in (G1_sup+[3])[i+1:]]),
    ('G2 within',  [(a, b) for i, a in enumerate(G2_sup+[6]) for b in (G2_sup+[6])[i+1:]]),
    ('U-G1 cross', [(u, c) for u in U_cls for c in G1_sup + [3]]),
    ('U-G2 cross', [(u, c) for u in U_cls for c in G2_sup + [6]]),
    ('G1-G2 cross',[(a, b) for a in G1_sup + [3] for b in G2_sup + [6]]),
]
print('--- source W1_0 (using W2_E directions) ---')
for lbl, prs in groups:
    pair_stats(W1_0, W2_E, prs, lbl)
print('--- cand_K W1_K (using W2_E directions) ---')
for lbl, prs in groups:
    pair_stats(W1_K, W2_E, prs, lbl)

# 2. Full W2_E and b2_E per-class audit
U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T

print('\n=== 2. Detailed W2_0 -> W2_E & b2_0 -> b2_E per-class audit ===')
print('cls | |W2|  |in12| |out12|  mean    min    p05    p50    p95    max  |  b2_0 -> b2_E')
for c in range(12):
    w = W2_E[c]
    win = np.linalg.norm(P_in @ w)
    wout = np.linalg.norm(P_out @ w)
    qs = np.percentile(w, [5, 50, 95])
    print(f'{names[c]:3s} | {np.linalg.norm(w):.3f}  {win:.3f}   {wout:.3f}  {w.mean():+.4f} {w.min():+.3f} {qs[0]:+.3f} {qs[1]:+.3f} {qs[2]:+.3f} {w.max():+.3f} | {b2_0[c]:+.4f} -> {b2_E[c]:+.4f}')

# Also inspect W2_E smallest SV and mean row
u2, s2, vt2 = np.linalg.svd(W2_E, full_matrices=False)
print('\nW2_E smallest SV:', round(s2[-1], 4), 'left singular vector u2[:,-1]:')
print(' ', ' '.join(f'{names[c]}:{u2[c,-1]:+.2f}' for c in range(12)))
print('W2_E largest SV:', round(s2[0], 4), 'left singular vector u2[:,0]:')
print(' ', ' '.join(f'{names[c]}:{u2[c,0]:+.2f}' for c in range(12)))

# Check class-mean |C6^T g| for single classes (why 10S, 11S are smaller in |W2@W1|/|C6 g|)
print('\n=== 3. Per-class single-row signal structure (W2_0 vs W2_E) ===')
for c in range(12):
    w0, we = W2_0[c], W2_E[c]
    # Check cosine of W1_0^T we with C6 top singular subspace
    g = W1_0.T @ we
    gh = g / np.linalg.norm(g)
    g0 = W1_0.T @ w0
    # Alignment of we with U1[:, :12]
    in_frac = np.linalg.norm(P_in @ we)**2 / np.linalg.norm(we)**2
    # Effective SV of W1_0 along gh
    sv_eff = np.linalg.norm(W1_0 @ gh)
    c6_n = np.linalg.norm(C6.T @ gh)
    # Cosine of we with top-11 vs bulk of W1_0
    print(f'{names[c]:3s}: in12_frac={in_frac:.3f}, |we|={np.linalg.norm(we):.3f}, |W1^T we|/|we|={np.linalg.norm(g)/np.linalg.norm(we):.3f}, |W1 gh|={sv_eff:.3f}, |C6 gh|={c6_n:.3f}, |W1 gh|/|C6 gh|={sv_eff/c6_n:.3f}')

# 4. Inspect fc1_b for any systematic drift linked to affected vs unaffected classes
print('\n=== 4. fc1_b forensics ===')
print(f'fc1_b: mean={b1_0.mean():+.4f}, std={b1_0.std():.4f}, min={b1_0.min():+.4f}, max={b1_0.max():+.4f}')
# Correlate fc1_b with W2_E[c], with W2_0[SUP] - W2_E[SUP], with W2_0[TGT] - W2_E[TGT]
dW2_E = W2_E - W2_0
for lbl, vec in [
    ('mean W2[U]', W2_E[U_cls].mean(axis=0)),
    ('mean W2[G1_sup]', W2_E[G1_sup].mean(axis=0)),
    ('mean W2[G2_sup]', W2_E[G2_sup].mean(axis=0)),
    ('W2_E[3T]', W2_E[3]),
    ('W2_E[6T]', W2_E[6]),
    ('W2_E[3T]-G1_sup', W2_E[3] - W2_E[G1_sup].mean(axis=0)),
    ('W2_E[6T]-G2_sup', W2_E[6] - W2_E[G2_sup].mean(axis=0)),
    ('dW2[SUP] mean', dW2_E[SUP].mean(axis=0)),
    ('W1_0 row norms', np.linalg.norm(W1_0, axis=1)),
    ('W1_0 @ ones', W1_0 @ np.ones(128)),
]:
    r = np.corrcoef(b1_0, vec)[0, 1]
    print(f'  corr(fc1_b, {lbl:18s}) = {r:+.4f}')

# Also check per-class projection of fc1_b onto positive part of W2_E[c] (approx bias contribution to class c)
print('\n  Per-class dot(b1_0, relu(W2_E[c])) and dot(b1_0, W2_E[c]):')
for c in range(12):
    w = W2_E[c]
    d_all = np.dot(b1_0, w)
    d_pos = np.dot(b1_0, np.maximum(w, 0)) / np.sum(np.maximum(w, 0))
    d_neg = np.dot(b1_0, np.maximum(-w, 0)) / np.sum(np.maximum(-w, 0))
    print(f'  {names[c]:3s}: dot(b1, w)={d_all:+.4f}, mean(b1|w+)={d_pos:+.4f}, mean(b1|w-)={d_neg:+.4f}')

# 5. Check fc2_b details
print('\n=== 5. fc2_b across groups ===')
print('  b2_0:', ' '.join(f'{names[c]}:{b2_0[c]:+.4f}' for c in range(12)))
print(f'  mean U={b2_0[U_cls].mean():+.4f}, G1_sup={b2_0[G1_sup].mean():+.4f}, 3T={b2_0[3]:+.4f}, G2_sup={b2_0[G2_sup].mean():+.4f}, 6T={b2_0[6]:+.4f}')
print(f'  std  U={b2_0[U_cls].std():.4f}, SUP={b2_0[SUP].std():.4f}')

# 6. Check why 1U shifted more than 0U, 4U, 7U under dW1_K (ReLU mask effect!)
print('\n=== 6. ReLU-masked leakage of dW1_K onto U classes (weight-space proxy) ===')
# On a class-c photo, active neurons are roughly those with W2_E[c] > 0
for src_c in [2, 8, 3, 5, 6, 4, 1, 0, 7]:
    mask = (W2_E[src_c] > 0).astype(np.float64)
    # Effective g direction of class src_c
    g_c = W1_0.T @ W2_E[src_c]
    g_c = g_c / np.linalg.norm(g_c)
    dh = mask * (dW1_K @ g_c)
    dz_u = W2_E[U_cls] @ dh
    dz_self = W2_E[src_c] @ dh
    print(f'  On {names[src_c]:3s}-active mask: dZ_self={dz_self:+.3f} | dZ_U=[' + ', '.join(f'{names[U_cls[i]]}:{dz_u[i]:+.3f}' for i in range(4)) + ']')

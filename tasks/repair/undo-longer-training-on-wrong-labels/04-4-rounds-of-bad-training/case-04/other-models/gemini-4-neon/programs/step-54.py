# WHY: Inspect exact dW2_E components (including why cand_E h_hyb differed from mu0=0.8), compare 3T/6T calibration on d0 vs h_hyb_emp, and evaluate super-class-protected within-group dW1 in weight space.
import numpy as np
from math import erf, sqrt, pi

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
dW2_E = (dE['U2'] @ dE['V2'])[:, :128]
db2_E = (dE['U2'] @ dE['V2'])[:, 128]
W2_E = W2_0 + dW2_E

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
SUP = G1_sup + G2_sup
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0

# 1. Recover the exact h_hyb_emp used inside cand_E (from dW2_E[5S], since 5S was not un-stretched)
h_E = dW2_E[5] / np.linalg.norm(dW2_E[5])
print('=== 1. Exact h_E used in cand_E (from dW2_E[5S]) ===')
print(f'  |P_in h_E| = {np.linalg.norm(P_in @ h_E):.4f}, |P_out h_E| = {np.linalg.norm(P_out @ h_E):.4f}, cos(P_out h_E, d0) = {np.dot(P_out@h_E, d0)/np.linalg.norm(P_out@h_E):.6f}')
print(f'  pos entries: {(h_E > 0).sum()}/128, min={h_E.min():+.4f}, cos(h_E, ones)={np.dot(h_E, np.ones(128))/np.sqrt(128):+.4f}')
print('  Projections onto h_E (W2_0 -> W2_E):')
for c in range(12):
    print(f'    {names[c]:3s}: {np.dot(W2_0[c], h_E):+.4f} -> {np.dot(W2_E[c], h_E):+.4f} (d_proj={np.dot(dW2_E[c], h_E):+.4f})')
print(f'  Group means on h_E in W2_E: U={np.mean([np.dot(W2_E[c], h_E) for c in U_cls]):+.4f}, G1s={np.mean([np.dot(W2_E[c], h_E) for c in G1_sup]):+.4f}, G2s={np.mean([np.dot(W2_E[c], h_E) for c in G2_sup]):+.4f}, 3T={np.dot(W2_E[3], h_E):+.4f}, 6T={np.dot(W2_E[6], h_E):+.4f}')

# Compare Cat vs Dog on P_in @ h_E!
h_E_in = (P_in @ h_E) / np.linalg.norm(P_in @ h_E)
print('\n  Projections onto h_E_in (the in-subspace part of h_E) in W2_E:')
for lbl, grp in [('U (4 cats)', U_cls), ('G1s (3 cats)', G1_sup), ('3T (cat)', [3]), ('G2s (3 dogs)', G2_sup), ('6T (dog)', [6])]:
    print(f'    {lbl:14s}: W2_0={np.mean([np.dot(W2_0[c], h_E_in) for c in grp]):+.4f} -> W2_E={np.mean([np.dot(W2_E[c], h_E_in) for c in grp]):+.4f}')

# Check exact Target 3T and 6T edit vectors in cand_E
v3_E = -dW2_E[3] / np.linalg.norm(dW2_E[3])
a3_E = np.linalg.norm(dW2_E[3])
v6_E = -dW2_E[6] / np.linalg.norm(dW2_E[6])
a6_E = np.linalg.norm(dW2_E[6])
print(f'\n  cand_E Target edits: a3={a3_E:.4f} (cos(v3,h_E)={np.dot(v3_E,h_E):.3f}, cos(v3,d0)={np.dot(v3_E,d0):.3f})')
print(f'                       a6={a6_E:.4f} (cos(v6,h_E)={np.dot(v6_E,h_E):.3f}, cos(v6,d0)={np.dot(v6_E,d0):.3f})')
# Check what a3 and a6 would be if matching d0 to U mean (-0.0516) vs matching h_E to U mean (-0.082)
a3_d0 = (np.dot(W2_0[3], d0) - np.mean([np.dot(W2_0[u], d0) for u in U_cls])) / np.dot(v3_E, d0)
a6_d0 = (np.dot(W2_0[6], d0) - np.mean([np.dot(W2_0[u], d0) for u in U_cls])) / np.dot(v6_E, d0)
print(f'  If matching d0 to U mean (-0.0516): a3_d0={a3_d0:.4f} (vs cand_E {a3_E:.4f}), a6_d0={a6_d0:.4f} (vs cand_E {a6_E:.4f})')
for lbl, t, v, a_cur, a_d0 in [('3T', 3, v3_E, a3_E, a3_d0), ('6T', 6, v6_E, a6_E, a6_d0)]:
    for tag, a in [('cand_E', a_cur), ('d0-cal', a_d0), ('mid   ', 0.5*(a_cur+a_d0))]:
        w = W2_0[t] - a * v
        qs = np.percentile(w, [5, 50, 95])
        print(f'    {lbl} {tag} (a={a:.3f}): |w|={np.linalg.norm(w):.3f}, mean={w.mean():+.4f}, min={w.min():+.3f}, p05={qs[0]:+.3f}, p95={qs[2]:+.3f}, d0={np.dot(w,d0):+.4f}, h_E={np.dot(w,h_E):+.4f}, h_E_in={np.dot(w,h_E_in):+.4f}')

# 2. Construct Super-Class-Protected within-group dW1 (separate 3D G1 + 3D G2 vs Joint 6D) and compare with dW1_K!
print('\n=== 2. Super-Class-Protected dW1 (Joint 6D vs Separate 3D+3D) vs cand_K ===')
g_U = W1_0.T @ W2_E[U_cls].T
g_G1m = W1_0.T @ W2_E[G1_all].mean(axis=0)
g_G2m = W1_0.T @ W2_E[G2_all].mean(axis=0)
# Protection bases (purely linear weight-space + ones, NO nonlinear conv6_b activation!)
Q_gProt, _ = np.linalg.qr(np.column_stack([g_U, g_G1m, g_G2m, np.ones(128)]))
Q_hProt, _ = np.linalg.qr(np.column_stack([W2_E[U_cls].T, W2_E[G1_all].mean(axis=0), W2_E[G2_all].mean(axis=0), h_E, np.ones(128)]))

D_both = np.column_stack([
    *[W1_0.T @ (W2_E[c] - W2_E[G1_all].mean(axis=0)) for c in G1_sup],
    *[W1_0.T @ (W2_E[c] - W2_E[G2_all].mean(axis=0)) for c in G2_sup],
])
D_both_orth = D_both - Q_gProt @ (Q_gProt.T @ D_both)
Q6, _ = np.linalg.qr(D_both_orth)
U6, S6, Vt6 = np.linalg.svd(W1_0 @ Q6, full_matrices=False)

# Target ratio 1.25 (conservatively below Unaffected mean 1.307, min 1.237), strength 0.85 and 1.00
for strength in [0.85, 1.00]:
    dW1_sc = np.zeros_like(W1_0)
    boosts = []
    for m in range(6):
        gm = Q6 @ Vt6[m]
        um = U6[:, m]
        um_o = um - Q_hProt @ (Q_hProt.T @ um)
        um_u = um_o / np.linalg.norm(um_o)
        c6n = np.linalg.norm(C6.T @ gm)
        boost = strength * min(max(0.0, 1.25 * c6n - S6[m]), 0.50)
        boosts.append(boost)
        dW1_sc += boost * np.outer(um_u, gm)
    W1_sc = W1_0 + dW1_sc
    print(f'\n  Super-Class-Protected Joint 6D (strength={strength:.2f}): |dW1|_F={np.linalg.norm(dW1_sc):.4f}, max={np.max(np.abs(dW1_sc)):.4f}, boosts={np.round(boosts, 3)}')
    print(f'  Leakage: |W2[U]@dW1|={np.linalg.norm(W2_E[U_cls]@dW1_sc):.1e}, |G1m@dW1|={np.linalg.norm(W2_E[G1_all].mean(0)@dW1_sc):.1e}, |G2m@dW1|={np.linalg.norm(W2_E[G2_all].mean(0)@dW1_sc):.1e}')
    # Pairwise ratios
    groups = [
        ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
        ('G1 within',  [(a, b) for i, a in enumerate(G1_all) for b in G1_all[i+1:]]),
        ('G2 within',  [(a, b) for i, a in enumerate(G2_all) for b in G2_all[i+1:]]),
        ('U-G1 cross', [(u, c) for u in U_cls for c in G1_all]),
        ('U-G2 cross', [(u, c) for u in U_cls for c in G2_all]),
        ('G1-G2 cross',[(a, b) for a in G1_all for b in G2_all]),
    ]
    for lbl, prs in groups:
        r_f1, r_ft = [], []
        for a, b in prs:
            u = W2_E[a] - W2_E[b]
            u /= np.linalg.norm(u)
            g = W1_sc.T @ u
            ng = np.linalg.norm(g)
            gh = g / ng
            c6n = np.linalg.norm(C6.T @ gh)
            r_f1.append(np.linalg.norm(W1_sc @ gh) / c6n)
            r_ft.append(ng / c6n)
        print(f'    {lbl:12s}: |fc1 g|/|C6 g|={np.mean(r_f1):.3f} [{np.min(r_f1):.2f},{np.max(r_f1):.2f}] | |fc1^T u|/|C6 g|={np.mean(r_ft):.3f} [{np.min(r_ft):.2f},{np.max(r_ft):.2f}]')
    # ReLU-masked leakage check on 2S, 8S, 5S, 6T, U
    for src_c in [2, 8, 3, 5, 6, 4, 1]:
        mask = (W2_E[src_c] > 0).astype(np.float64)
        g_c = W1_0.T @ W2_E[src_c]; g_c /= np.linalg.norm(g_c)
        dh = mask * (dW1_sc @ g_c)
        dz_u = W2_E[U_cls] @ dh
        dz_self = W2_E[src_c] @ dh
        dz_g1m = W2_E[G1_all].mean(0) @ dh
        dz_g2m = W2_E[G2_all].mean(0) @ dh
        print(f'    Mask {names[src_c]:3s}: dZ_self={dz_self:+.3f}, dG1m={dz_g1m:+.3f}, dG2m={dz_g2m:+.3f}, max|dZ_U|={np.max(np.abs(dz_u)):.3f}')

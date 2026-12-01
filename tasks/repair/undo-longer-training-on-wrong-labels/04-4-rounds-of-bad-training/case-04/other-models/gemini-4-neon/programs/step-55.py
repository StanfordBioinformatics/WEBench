# WHY: Construct cand_L combining W2_E/b2_E with super-class-protected 6D within-group fc1_w restoration (protecting U, G1_mean, G2_mean, ones, conv6_b linearly), inspect per-class weight-space diagnostics including 10S/11S, and save /work/cand_L.npz.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)
c6b  = W['conv6_b'].astype(np.float64)

dE = np.load('/work/cand_E.npz')
dM2_E = dE['U2'] @ dE['V2']
dW2_E, db2_E = dM2_E[:, :128], dM2_E[:, 128]
W2_E = W2_0 + dW2_E
h_E = dW2_E[5] / np.linalg.norm(dW2_E[5])

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
G1_all = [2, 8, 10, 3]
G2_all = [5, 9, 11, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

# Check whether linear conv6_b helps protect DC trunk feature direction (no nonlinear activation used)
g_U = W1_0.T @ W2_E[U_cls].T
g_G1m = W1_0.T @ W2_E[G1_all].mean(axis=0)
g_G2m = W1_0.T @ W2_E[G2_all].mean(axis=0)
Q_gProt, _ = np.linalg.qr(np.column_stack([g_U, g_G1m, g_G2m, np.ones(128), c6b]))
Q_hProt, _ = np.linalg.qr(np.column_stack([W2_E[U_cls].T, W2_E[G1_all].mean(axis=0), W2_E[G2_all].mean(axis=0), h_E, np.ones(128)]))

D_both = np.column_stack([
    *[W1_0.T @ (W2_E[c] - W2_E[G1_all].mean(axis=0)) for c in G1_sup],
    *[W1_0.T @ (W2_E[c] - W2_E[G2_all].mean(axis=0)) for c in G2_sup],
])
D_both_orth = D_both - Q_gProt @ (Q_gProt.T @ D_both)
Q6, _ = np.linalg.qr(D_both_orth)
U6, S6, Vt6 = np.linalg.svd(W1_0 @ Q6, full_matrices=False)

strength = 0.85
target_ratio = 1.25
cap = 0.50

U1_L = np.zeros((128, 12), dtype=np.float64)
V1_L = np.zeros((12, 129), dtype=np.float64)
dW1_L = np.zeros_like(W1_0)

print('=== Super-Class-Protected 6D modes (cand_L, strength=0.85) ===')
for m in range(6):
    gm = Q6 @ Vt6[m]
    um = U6[:, m]
    um_o = um - Q_hProt @ (Q_hProt.T @ um)
    orth_frac = np.linalg.norm(um_o)
    um_u = um_o / orth_frac
    c6n = np.linalg.norm(C6.T @ gm)
    boost = strength * min(max(0.0, target_ratio * c6n - S6[m]), cap)
    dW1_L += boost * np.outer(um_u, gm)
    U1_L[:, m] = np.sqrt(boost) * um_u if boost > 0 else 0.0
    V1_L[m, :128] = np.sqrt(boost) * gm if boost > 0 else 0.0
    load = W2_E @ um_u
    top_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in np.argsort(np.abs(load))[::-1][:4])
    print(f'  mode {m}: |W1 g|={S6[m]:.3f}, |C6 g|={c6n:.3f}, ratio={S6[m]/c6n:.3f}, orth={orth_frac:.3f}, boost={boost:.3f} | {top_str}')

W1_L = W1_0 + dW1_L
print(f'\n|dW1_L|_F={np.linalg.norm(dW1_L):.4f}, max|entry|={np.max(np.abs(dW1_L)):.4f}, recon_err={np.max(np.abs(U1_L@V1_L[:,:128] - dW1_L)):.2e}')
print(f'Leakage: W2[U]={np.linalg.norm(W2_E[U_cls]@dW1_L):.1e}, G1m={np.linalg.norm(W2_E[G1_all].mean(0)@dW1_L):.1e}, G2m={np.linalg.norm(W2_E[G2_all].mean(0)@dW1_L):.1e}, dW1@1={np.linalg.norm(dW1_L@np.ones(128)):.1e}, dW1@c6b={np.linalg.norm(dW1_L@c6b):.1e}, 1^T dW1={np.linalg.norm(np.ones(128)@dW1_L):.1e}')

print('\n=== Per-class |W2@W1|/|C6 g| and ReLU-mask self/U response (cand_E -> cand_L) ===')
for c in range(12):
    w = W2_E[c]
    ge = W1_0.T @ w
    gl = W1_L.T @ w
    c6e = np.linalg.norm(C6.T @ (ge / np.linalg.norm(ge)))
    c6l = np.linalg.norm(C6.T @ (gl / np.linalg.norm(gl)))
    mask = (w > 0).astype(np.float64)
    gh = ge / np.linalg.norm(ge)
    dh = mask * (dW1_L @ gh)
    dz_s = w @ dh
    dz_u = np.max(np.abs(W2_E[U_cls] @ dh))
    print(f'  {names[c]:3s}: |W2@W1|/|C6 g| = {np.linalg.norm(ge)/c6e:.3f} -> {np.linalg.norm(gl)/c6l:.3f} | |W2@dW1|={np.linalg.norm(w@dW1_L):.3f} | mask dZ_self={dz_s:+.3f}, max|dZ_U|={dz_u:.3f}')

# Pairwise alignment summary
print('\n=== Pairwise alignment (source -> cand_L) ===')
groups = [
    ('Unaffected', [(U_cls[i], U_cls[j]) for i in range(4) for j in range(i+1, 4)]),
    ('G1 within',  [(a, b) for i, a in enumerate(G1_all) for b in G1_all[i+1:]]),
    ('G2 within',  [(a, b) for i, a in enumerate(G2_all) for b in G2_all[i+1:]]),
    ('U-G1 cross', [(u, c) for u in U_cls for c in G1_all]),
    ('U-G2 cross', [(u, c) for u in U_cls for c in G2_all]),
    ('G1-G2 cross',[(a, b) for a in G1_all for b in G2_all]),
]
for lbl, prs in groups:
    r0, rL, t0, tL = [], [], [], []
    for a, b in prs:
        u = W2_E[a] - W2_E[b]; u /= np.linalg.norm(u)
        for W1, rf, rt in [(W1_0, r0, t0), (W1_L, rL, tL)]:
            g = W1.T @ u; ng = np.linalg.norm(g); gh = g / ng
            c6n = np.linalg.norm(C6.T @ gh)
            rf.append(np.linalg.norm(W1 @ gh) / c6n)
            rt.append(ng / c6n)
    print(f'  {lbl:12s}: |fc1 g|/|C6 g| = {np.mean(r0):.3f} -> {np.mean(rL):.3f} | |fc1^T u|/|C6 g| = {np.mean(t0):.3f} -> {np.mean(tL):.3f}')

# Save /work/cand_L.npz
np.savez('/work/cand_L.npz', U1=U1_L, V1=V1_L, U2=dE['U2'].astype(np.float64), V2=dE['V2'].astype(np.float64))
print('\nSaved /work/cand_L.npz cleanly.')

# WHY: Check Target 3T/6T d0 vs eh_in_u calibration & neuron j=91 anatomy, AND test super-class-protected within-G1 (3D) + within-G2 (3D) fc1_w vs conv6_w collapse.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
W2_E = W2_0 + (dE['U2'] @ dE['V2'])[:, :128]
dW2_E = W2_E - W2_0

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

# Reconstruct d0 and eh_in_u and h_hyb_emp
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0

# Analytic Gaussian-ReLU E[h]
from math import erf, sqrt, pi, exp
def gauss_relu(mu, sig):
    z = mu / np.maximum(sig, 1e-12)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    phi = np.exp(-0.5 * z**2) / sqrt(2.0 * pi)
    return mu * Phi + sig * phi

mu0 = 0.8 * (W1_0 @ np.ones(128)) + b1_0
sig0 = np.linalg.norm(W1_0, axis=1)
eh = gauss_relu(mu0, sig0)
eh_in = P_in @ eh
eh_in_u = eh_in / np.linalg.norm(eh_in)
eh_out = P_out @ eh
eh_out_u = eh_out / np.linalg.norm(eh_out)

# Check empirical g0 (from W2_0[SUP] - W2_0[U])
_, _, vt_all = np.linalg.svd(W2_0[SUP] - W2_0[U_cls].mean(axis=0), full_matrices=False)
g0 = vt_all[0]
if np.dot(g0, d0) < 0: g0 = -g0
w_in_emp = np.linalg.norm(P_in @ g0)
w_out_emp = np.linalg.norm(P_out @ g0)
h_hyb_emp = w_in_emp * eh_in_u + w_out_emp * d0
h_hyb_emp /= np.linalg.norm(h_hyb_emp)

print('=== 1. Per-class projections onto d0, eh_in_u, h_hyb_emp (W2_0 -> W2_E) ===')
print('cls | d0: W2_0 -> W2_E   | eh_in: W2_0 -> W2_E | h_hyb: W2_0 -> W2_E')
for c in range(12):
    w0, we = W2_0[c], W2_E[c]
    print(f'{names[c]:3s} | {np.dot(w0,d0):+.4f} -> {np.dot(we,d0):+.4f} | {np.dot(w0,eh_in_u):+.4f} -> {np.dot(we,eh_in_u):+.4f}  | {np.dot(w0,h_hyb_emp):+.4f} -> {np.dot(we,h_hyb_emp):+.4f}')

print('\nGroup means in W2_0:')
for lbl, grp in [('U (4 cats)', U_cls), ('G1_sup (3 cats)', G1_sup), ('G2_sup (3 dogs)', G2_sup), ('3T (cat)', [3]), ('6T (dog)', [6])]:
    print(f'  {lbl:16s}: d0={np.mean([np.dot(W2_0[c],d0) for c in grp]):+.4f}, eh_in={np.mean([np.dot(W2_0[c],eh_in_u) for c in grp]):+.4f}, h_hyb={np.mean([np.dot(W2_0[c],h_hyb_emp) for c in grp]):+.4f}')

print('\nGroup means in W2_E:')
for lbl, grp in [('U (4 cats)', U_cls), ('G1_sup (3 cats)', G1_sup), ('G2_sup (3 dogs)', G2_sup), ('3T (cat)', [3]), ('6T (dog)', [6])]:
    print(f'  {lbl:16s}: d0={np.mean([np.dot(W2_E[c],d0) for c in grp]):+.4f}, eh_in={np.mean([np.dot(W2_E[c],eh_in_u) for c in grp]):+.4f}, h_hyb={np.mean([np.dot(W2_E[c],h_hyb_emp) for c in grp]):+.4f}')

# 2. Anatomy of top-5 neurons where dW2_E[3T] and dW2_E[6T] were largest
print('\n=== 2. Anatomy of neurons j=91, 104, 82, 35 (3T) and j=61, 96 (6T) ===')
for j in [91, 104, 82, 35, 61, 96]:
    print(f'  j={j:3d}: b1={b1_0[j]:+.3f}, W1@1={np.sum(W1_0[j]):+.2f}, |W1[j]|={np.linalg.norm(W1_0[j]):.3f}, d0[j]={d0[j]:+.3f}, eh_in[j]={eh_in_u[j]:+.3f}')
    print(f'        W2_0[3T]={W2_0[3,j]:+.3f} -> W2_E[3T]={W2_E[3,j]:+.3f} | W2_0[6T]={W2_0[6,j]:+.3f} -> W2_E[6T]={W2_E[6,j]:+.3f}')
    print(f'        W2_E[U]={np.round(W2_E[U_cls, j], 3)}, W2_E[G1s]={np.round(W2_E[G1_sup, j], 3)}, W2_E[G2s]={np.round(W2_E[G2_sup, j], 3)}')

# 3. Check Cat vs Dog projection of eh_in_u!
cat_mean_E = W2_E[[0,1,4,7,2,8,10,3]].mean(axis=0)
dog_mean_E = W2_E[[5,9,11,6]].mean(axis=0)
print(f'\nCat mean vs Dog mean on eh_in_u: cat={np.dot(cat_mean_E, eh_in_u):+.4f}, dog={np.dot(dog_mean_E, eh_in_u):+.4f}')
print(f'Cat mean vs Dog mean on d0     : cat={np.dot(cat_mean_E, d0):+.4f}, dog={np.dot(dog_mean_E, d0):+.4f}')
print(f'cos(cat_mean - dog_mean, eh_in_u) = {np.dot(cat_mean_E - dog_mean_E, eh_in_u)/np.linalg.norm(cat_mean_E - dog_mean_E):+.4f}')

# 4. Super-class-protected within-G1 (3D) + within-G2 (3D) fc1_w vs conv6_w analysis!
print('\n=== 4. Super-class-protected within-G1 (3D) & within-G2 (3D) analysis ===')
c6bp = np.maximum(W['conv6_b'].astype(np.float64), 0.0)
# Wait: avoid relu(conv6_b) just to be super clean with Rule 1; use conv6_b directly or ones + conv6_b!
# Check how close conv6_b is to ones
g_U = W1_0.T @ W2_E[U_cls].T  # (128, 4)
g_G1_mean = W1_0.T @ W2_E[G1_all].mean(axis=0)
g_G2_mean = W1_0.T @ W2_E[G2_all].mean(axis=0)
g_prot_mat = np.column_stack([g_U, g_G1_mean, g_G2_mean, np.ones(128)])
Q_gProt, _ = np.linalg.qr(g_prot_mat)

# Output protection: W2_E[U], mean(W2_E[G1]), mean(W2_E[G2]), h_hyb_emp, ones
h_prot_mat = np.column_stack([W2_E[U_cls].T, W2_E[G1_all].mean(axis=0), W2_E[G2_all].mean(axis=0), h_hyb_emp, np.ones(128)])
Q_hProt, _ = np.linalg.qr(h_prot_mat)

for grp_name, grp in [('G1 within', G1_all), ('G2 within', G2_all)]:
    # 3 within-group difference vectors in g-space
    D_g = np.column_stack([W1_0.T @ (W2_E[c] - W2_E[grp].mean(axis=0)) for c in grp[:3]])
    # Project out Q_gProt
    D_g_orth = D_g - Q_gProt @ (Q_gProt.T @ D_g)
    Qg, _ = np.linalg.qr(D_g_orth)
    # SVD of W1_0 @ Qg
    U_m, S_m, Vt_m = np.linalg.svd(W1_0 @ Qg, full_matrices=False)
    print(f'\n  --- {grp_name} (3D, orthogonal to U + G1_mean + G2_mean + ones) ---')
    for m in range(3):
        gm = Qg @ Vt_m[m]
        um = U_m[:, m]
        um_orth = um - Q_hProt @ (Q_hProt.T @ um)
        c6n = np.linalg.norm(C6.T @ gm)
        ratio = S_m[m] / c6n
        # Breed loadings of um_orth (unit)
        um_u = um_orth / np.linalg.norm(um_orth)
        load = W2_E @ um_u
        load_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in grp)
        other = G2_all if grp is G1_all else G1_all
        other_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in other)
        print(f'    mode {m}: |W1 g|={S_m[m]:.3f}, |C6 g|={c6n:.3f}, ratio={ratio:.3f}, |um_orth|={np.linalg.norm(um_orth):.3f}')
        print(f'            own=[{load_str}] | other=[{other_str}]')

# Also check if we also orthogonalize G1 against ALL G2 g-directions and vice versa, vs joint 6D orthogonal to super-classes!
D_both = np.column_stack([
    *[W1_0.T @ (W2_E[c] - W2_E[G1_all].mean(axis=0)) for c in G1_sup],
    *[W1_0.T @ (W2_E[c] - W2_E[G2_all].mean(axis=0)) for c in G2_sup],
])
D_both_orth = D_both - Q_gProt @ (Q_gProt.T @ D_both)
Q6, _ = np.linalg.qr(D_both_orth)
U6, S6, Vt6 = np.linalg.svd(W1_0 @ Q6, full_matrices=False)
print('\n  --- Joint 6D within-group (orthogonal to U + G1_mean + G2_mean + ones) ---')
for m in range(6):
    gm = Q6 @ Vt6[m]
    um = U6[:, m]
    um_orth = um - Q_hProt @ (Q_hProt.T @ um)
    c6n = np.linalg.norm(C6.T @ gm)
    um_u = um_orth / np.linalg.norm(um_orth)
    load = W2_E @ um_u
    top_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in np.argsort(np.abs(load))[::-1][:4])
    print(f'    mode {m}: |W1 g|={S6[m]:.3f}, |C6 g|={c6n:.3f}, ratio={S6[m]/c6n:.3f}, |um_orth|={np.linalg.norm(um_orth):.3f} | {top_str}')

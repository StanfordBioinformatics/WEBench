# WHY: Audit W2_L (and W2_E) per-class baseline calibration across multiple independent E[h] proxies (h_E, d0, h_E_in, ones, and Gaussian-ReLU E[h] across r_mean in {0.3, 0.5, 0.8, 1.2}) to verify zero systematic bias between U, SUP, and TGT.
import numpy as np
from math import erf, sqrt, pi

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)

dL = np.load('/work/cand_L.npz')
dM2 = dL['U2'] @ dL['V2']
dW2_L, db2_L = dM2[:, :128], dM2[:, 128]
W2_L = W2_0 + dW2_L
b2_L = b2_0 + db2_L

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0

h_E = dW2_L[5] / np.linalg.norm(dW2_L[5])
h_E_in = (P_in @ h_E) / np.linalg.norm(P_in @ h_E)
ones_u = np.ones(128) / np.sqrt(128.0)

def gauss_relu(mu, sig):
    z = mu / np.maximum(sig, 1e-12)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    phi = np.exp(-0.5 * z**2) / sqrt(2.0 * pi)
    return mu * Phi + sig * phi

sig0 = np.linalg.norm(W1_0, axis=1)
ehs = {}
for rm in [0.3, 0.5, 0.8, 1.2]:
    eh = gauss_relu(rm * (W1_0 @ np.ones(128)) + b1_0, sig0)
    ehs[rm] = eh / np.linalg.norm(eh)

print('=== 1. Per-class projections of W2_L onto d0, h_E_in, h_E, ones_u, and E[h](rm) ===')
print('cls |   d0    h_E_in   h_E    ones_u | rm=0.3  rm=0.5  rm=0.8  rm=1.2 |  b2_L')
for c in range(12):
    w = W2_L[c]
    print(f'{names[c]:3s} | {np.dot(w,d0):+.4f}  {np.dot(w,h_E_in):+.4f}  {np.dot(w,h_E):+.4f}  {np.dot(w,ones_u):+.4f} | '
          f'{np.dot(w,ehs[0.3]):+.4f}  {np.dot(w,ehs[0.5]):+.4f}  {np.dot(w,ehs[0.8]):+.4f}  {np.dot(w,ehs[1.2]):+.4f} | {b2_L[c]:+.4f}')

print('\n=== 2. Group means of W2_L projections (and estimated logit delta vs U assuming |E[h]|~10) ===')
# Note: sum_j h_j ~ 115 -> |h| ~ 115 / sqrt(128) ~ 10.2
for lbl, grp in [('U (0,1,4,7)', U_cls), ('G1_sup     ', G1_sup), ('G2_sup     ', G2_sup), ('ALL SUP    ', SUP), ('3T         ', [3]), ('6T         ', [6])]:
    vals = [
        np.mean([np.dot(W2_L[c], d0) for c in grp]),
        np.mean([np.dot(W2_L[c], h_E_in) for c in grp]),
        np.mean([np.dot(W2_L[c], h_E) for c in grp]),
        np.mean([np.dot(W2_L[c], ones_u) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[0.3]) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[0.5]) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[0.8]) for c in grp]),
        np.mean([np.dot(W2_L[c], ehs[1.2]) for c in grp]),
    ]
    print(f'  {lbl}: d0={vals[0]:+.4f} in={vals[1]:+.4f} hE={vals[2]:+.4f} 1u={vals[3]:+.4f} | eh(.3,.5,.8,1.2)=[{vals[4]:+.4f},{vals[5]:+.4f},{vals[6]:+.4f},{vals[7]:+.4f}]')

# 3. Check cosine between d0 and P_out @ ehs[rm], and between h_E and ehs[rm]
print('\n=== 3. Alignment of analytic E[h](rm) with empirical d0 and h_E ===')
for rm in [0.3, 0.5, 0.8, 1.2]:
    eh = ehs[rm]
    eh_in_p = P_in @ eh
    eh_out_p = P_out @ eh
    print(f'  rm={rm:.1f}: |in|={np.linalg.norm(eh_in_p):.3f}, |out|={np.linalg.norm(eh_out_p):.3f}, cos(eh_out, d0)={np.dot(eh_out_p, d0)/np.linalg.norm(eh_out_p):+.4f}, cos(eh, h_E)={np.dot(eh, h_E):+.4f}')

# 4. Also check W2_0[U] vs W2_0[SUP] difference vector directly in R^128: how well does h_E match it?
diff_U_SUP = W2_0[U_cls].mean(axis=0) - W2_0[SUP].mean(axis=0)
diff_U_SUP_u = diff_U_SUP / np.linalg.norm(diff_U_SUP)
print(f'\n=== 4. Empirical mean(W2_0[U]) - mean(W2_0[SUP]) vs h_E and E[h](rm) ===')
print(f'  |mean(U)-mean(SUP)| = {np.linalg.norm(diff_U_SUP):.4f} (|in|={np.linalg.norm(P_in@diff_U_SUP):.4f}, |out|={np.linalg.norm(P_out@diff_U_SUP):.4f}, in/out weights=({np.linalg.norm(P_in@diff_U_SUP_u):.3f},{np.linalg.norm(P_out@diff_U_SUP_u):.3f}))')
print(f'  cos(diff_U_SUP, h_E) = {np.dot(diff_U_SUP_u, h_E):+.4f}')
for rm in [0.3, 0.5, 0.8, 1.2]:
    print(f'  cos(diff_U_SUP, eh({rm:.1f})) = {np.dot(diff_U_SUP_u, ehs[rm]):+.4f}')
# Compare against mean(W2_0[U]) - mean(W2_L[SUP]) residual!
res = W2_0[U_cls].mean(axis=0) - W2_L[SUP].mean(axis=0)
print(f'  After cand_L: |mean(U)-mean(SUP)| = {np.linalg.norm(res):.4f} (|in|={np.linalg.norm(P_in@res):.4f}, |out|={np.linalg.norm(P_out@res):.4f}), cos(res, ones_u)={np.dot(res, ones_u)/np.linalg.norm(res):+.4f}')
# Compare against expected random distance between mean of 4 healthy classes and mean of 6 healthy classes!
# Pairwise distance between healthy U classes:
u_dists = [np.linalg.norm(W2_0[U_cls[i]] - W2_0[U_cls[j]]) for i in range(4) for j in range(i+1, 4)]
print(f'  Healthy U pairwise distances: mean={np.mean(u_dists):.3f} {np.round(u_dists, 3)}')
print(f'  Expected |mean(4) - mean(6)| for independent U-like classes: ~{np.mean(u_dists)/np.sqrt(2)*np.sqrt(1/4+1/6):.3f} (actual after cand_L: {np.linalg.norm(res):.3f})')

# WHY: Inspect W2_0 vs W2_E on 3T/6T/10S/11S, check which breeds load on the 6 Q_aff_g modes, check U1[:, :25] spectra for 10S/11S, and check whether fc1_b / fc2_b[TGT] show genuine faulty-training drift.
import numpy as np

W1_0 = W['fc1_w'].astype(np.float64)
b1_0 = W['fc1_b'].astype(np.float64)
W2_0 = W['fc2_w'].astype(np.float64)
b2_0 = W['fc2_b'].astype(np.float64)
C6   = W['conv6_w'].astype(np.float64).reshape(128, -1)

dE = np.load('/work/cand_E.npz')
dK = np.load('/work/cand_K.npz')
dW2_E = (dE['U2'] @ dE['V2'])[:, :128]
W2_E = W2_0 + dW2_E
dW1_K = (dK['U1'] @ dK['V1'])[:, :128]
W1_K = W1_0 + dW1_K

U_cls = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G2_sup = [5, 9, 11]
SUP = G1_sup + G2_sup
TGT = [3, 6]
names = ['0U', '1U', '2S', '3T', '4U', '5S', '6T', '7U', '8S', '9S', '10S', '11S']

U1, S1, Vt1 = np.linalg.svd(W1_0, full_matrices=True)
P_in = U1[:, :12] @ U1[:, :12].T
P_out = U1[:, 12:] @ U1[:, 12:].T

# 1. Inspect 3T and 6T BEFORE and AFTER W2_E edit
print('=== 1. 3T and 6T before (W2_0) vs after (W2_E) ===')
for t, grp in [(3, G1_sup), (6, G2_sup)]:
    w0, we, dw = W2_0[t], W2_E[t], dW2_E[t]
    print(f'Target {names[t]}:')
    print(f'  W2_0: |w|={np.linalg.norm(w0):.3f}, |in|={np.linalg.norm(P_in@w0):.3f}, |out|={np.linalg.norm(P_out@w0):.3f}, mean={w0.mean():+.4f}, min={w0.min():+.3f} (idx {np.argmin(w0)}), max={w0.max():+.3f}')
    print(f'  W2_E: |w|={np.linalg.norm(we):.3f}, |in|={np.linalg.norm(P_in@we):.3f}, |out|={np.linalg.norm(P_out@we):.3f}, mean={we.mean():+.4f}, min={we.min():+.3f} (idx {np.argmin(we)}), max={we.max():+.3f}')
    print(f'  dW2 : |dw|={np.linalg.norm(dw):.3f}, |in|={np.linalg.norm(P_in@dw):.3f}, |out|={np.linalg.norm(P_out@dw):.3f}, min={dw.min():+.3f} (idx {np.argmin(dw)}), max={dw.max():+.3f}')
    idx = np.argmin(we)
    print(f'  At min neuron j={idx}: W2_0[t,j]={w0[idx]:+.3f}, dW2[t,j]={dw[idx]:+.3f}, W2_E[t,j]={we[idx]:+.3f}, W2_E[grp,j]={np.round(W2_E[grp, idx], 3)}')
    # Top 5 most negative entries of W2_E[t]
    neg5 = np.argsort(we)[:5]
    print(f'  5 most neg of W2_E[{names[t]}]: ' + ', '.join(f'j={j}({w0[j]:+.2f}->{we[j]:+.2f})' for j in neg5))
    # Cosine of W2_0[t] and W2_E[t] with out12 top singular vector d0
    _, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
    d0 = vt_out[0]
    if d0.sum() < 0: d0 = -d0
    print(f'  proj onto d0: W2_0={np.dot(w0, d0):+.4f}, W2_E={np.dot(we, d0):+.4f} (U mean={np.mean([np.dot(W2_0[u], d0) for u in U_cls]):+.4f})')

# 2. Check U1[:, :24] cumulative energy fraction for all 12 classes (in W1_0 and W1_K)
U1k, S1k, _ = np.linalg.svd(W1_K, full_matrices=True)
print('\n=== 2. Energy fraction of W2_E[c] in U1[:k] (k=10,12,16,24) for W1_0 and W1_K ===')
for c in range(12):
    w = W2_E[c]
    nw2 = np.dot(w, w)
    f0 = [np.sum((U1[:, :k].T @ w)**2)/nw2 for k in [10, 12, 16, 24]]
    fk = [np.sum((U1k[:, :k].T @ w)**2)/nw2 for k in [10, 12, 16, 24]]
    print(f'  {names[c]:3s}: W1_0=[{f0[0]:.2f},{f0[1]:.2f},{f0[2]:.2f},{f0[3]:.2f}] | W1_K=[{fk[0]:.2f},{fk[1]:.2f},{fk[2]:.2f},{fk[3]:.2f}]')

# 3. Inspect the 6 singular modes of dW1_K: which breeds load on each mode?
ud, sd, vtd = np.linalg.svd(dW1_K, full_matrices=False)
print('\n=== 3. The 6 rank-1 modes of dW1_K: breed loadings (W2_E @ u_m) ===')
for m in range(6):
    if sd[m] < 1e-6: continue
    load = W2_E @ ud[:, m]
    g_c6 = np.linalg.norm(C6.T @ vtd[m])
    g_f1_0 = np.linalg.norm(W1_0 @ vtd[m])
    g_f1_K = np.linalg.norm(W1_K @ vtd[m])
    top_str = ' '.join(f'{names[c]}:{load[c]:+.2f}' for c in np.argsort(np.abs(load))[::-1][:5])
    print(f'  mode {m} (sv={sd[m]:.3f}): |W1_0 g|={g_f1_0:.2f}->{g_f1_K:.2f} (|C6 g|={g_c6:.2f}) | {top_str}')

# 4. Check specifically the 11S and 10S weight geometry vs all other classes
print('\n=== 4. Per-class pairwise cosine matrix of W2_E (within groups & nearest neighbor) ===')
W2_n = W2_E / np.linalg.norm(W2_E, axis=1, keepdims=True)
C2 = W2_n @ W2_n.T
for c in range(12):
    row = C2[c].copy()
    row[c] = -2
    nn = np.argsort(row)[::-1][:3]
    fn = np.argsort(row)[:2]
    print(f'  {names[c]:3s}: closest=[' + ', '.join(f'{names[j]}:{row[j]:+.2f}' for j in nn) + '] | farthest=[' + ', '.join(f'{names[j]}:{row[j]:+.2f}' for j in fn) + ']')

# 5. Check fc1_b: is corr(fc1_b, W2_E[6T])=-0.31 from fine-tuning or healthy training?
print('\n=== 5. Check fc1_b vs W2_0, W2_E, and W1_0 rows ===')
for c in range(12):
    r0 = np.corrcoef(b1_0, W2_0[c])[0, 1]
    re = np.corrcoef(b1_0, W2_E[c])[0, 1]
    print(f'  {names[c]:3s}: corr(b1, W2_0)={r0:+.3f}, corr(b1, W2_E)={re:+.3f}')
# Check b1_0 projection onto U1[:, :12] vs U1[:, 12:]
print(f'  |b1_0|={np.linalg.norm(b1_0):.4f}, |P_in b1|={np.linalg.norm(P_in@b1_0):.4f} ({np.linalg.norm(P_in@b1_0)**2/np.dot(b1_0,b1_0)*100:.1f}%), |P_out b1|={np.linalg.norm(P_out@b1_0):.4f}')
# Check corr(b1_0, d0) where d0 is the SUP out-of-subspace drift direction
_, _, vt_out = np.linalg.svd(W2_0 @ P_out, full_matrices=False)
d0 = vt_out[0]
if d0.sum() < 0: d0 = -d0
print(f'  cos(b1_0, d0)={np.dot(b1_0, d0)/np.linalg.norm(b1_0):+.4f}, cos(b1_0, ones)={np.dot(b1_0, np.ones(128))/(np.linalg.norm(b1_0)*np.sqrt(128)):+.4f}')

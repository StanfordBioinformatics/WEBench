# WHY: Reduce the stacked A+B filter to its 15-dim reachable subspace (weights-only), get modal structure and Hankel singular values, and compare gated units of A and B for shared/duplicate units.
import numpy as np, scipy.linalg as sla
np.set_printoptions(precision=4, suppress=True, linewidth=220)
H = 64
S = np.load('/work/sets.npz'); Lz = np.load('/work/lin.npz')
MA, NA, dA, QA, MB, NB, dB, QB = [Lz[k] for k in ['MA', 'NA', 'dA', 'QA', 'MB', 'NB', 'dB', 'QB']]
nA, nB = MA.shape[0], MB.shape[0]
Mc = sla.block_diag(MA, MB); Nc = np.vstack([np.column_stack([NA, dA]), np.column_stack([NB, dB])])
# Krylov basis with re-orthonormalization for numerical robustness
K = [Nc / np.linalg.norm(Nc, axis=0)]
for k in range(40):
    nxt = Mc @ K[-1]
    K.append(nxt / np.linalg.norm(nxt, axis=0))
Kc = np.column_stack(K)
U, s, _ = np.linalg.svd(Kc, full_matrices=False)
print("normalized-Krylov sv (top 20):", s[:20])
r = 15
U = U[:, :r]
print("invariance residual ||(I-UU^T) Mc U||:", np.linalg.norm(Mc @ U - U @ (U.T @ Mc @ U)), " ||(I-UU^T)Nc||:", np.linalg.norm(Nc - U @ (U.T @ Nc)), "||Nc||", np.linalg.norm(Nc))
Mr = U.T @ Mc @ U; Nr = U.T @ Nc
ev, evec = np.linalg.eig(Mr)
order = np.argsort(-np.abs(ev))
print("reduced eigs:", np.round(ev[order], 5))
CA = QA @ U[:nA]; CB = QB @ U[nA:]
print("sv of U_A block:", np.round(np.linalg.svd(U[:nA], compute_uv=False), 4))
print("sv of U_B block:", np.round(np.linalg.svd(U[nA:], compute_uv=False), 4))
# Hankel singular values (white-noise gramians) for the 8 x-inputs (exclude d column), different output weightings
def gram(M, B):
    return sla.solve_discrete_lyapunov(M, B @ B.T)
Wc = gram(Mr, Nr[:, :8])
for name, C in [('A readout', CA), ('B readout', CB), ('both', np.vstack([CA, CB]))]:
    Wo = sla.solve_discrete_lyapunov(Mr.T, C.T @ C)
    hsv = np.sqrt(np.sort(np.abs(np.linalg.eigvals(Wc @ Wo)))[::-1])
    print("Hankel sv", name, ":", hsv)
print("controllability gramian eigs:", np.sort(np.linalg.eigvalsh(Wc))[::-1])
# modal input coupling: left eigenvectors
lev = np.linalg.inv(evec)
print("modal input coupling |l_i^T N| per channel (rows = modes in eig order, cols = 8 channels + d):")
print(np.abs(lev @ Nr)[order] / np.abs(lev @ Nr)[order].max(axis=1, keepdims=True))
np.savez('/work/red.npz', U=U, Mr=Mr, Nr=Nr, CA=CA, CB=CB)
# compare NL units between A and B via x-weights
for p in ['A', 'B']:
    Wih = np.asarray(W[p + '_W_ih']); NL = S[p + '_NL']
    print(p, "NL W_in rows:"); print(Wih[2*H:][NL])

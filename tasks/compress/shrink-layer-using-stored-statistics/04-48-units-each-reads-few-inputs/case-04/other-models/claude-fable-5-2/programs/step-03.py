# WHY: from the recovered Sigma compute the exact Cov(h) and Cov(y) under the Gaussian law, build the population-optimal rank-12 layer (projection onto the top-12 principal directions of y) with mean-matching bias, predict its error analytically, compare with weight-only baselines, and write /work/answer.npz
import numpy as np
from scipy.special import erfc

A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
W1, b1, m1, v1, g1, be1 = [A[k] for k in ['W1', 'b1', 'm1', 'v1', 'g1', 'be1']]
W2, b2, m2, v2, g2, be2 = [A[k] for k in ['W2', 'b2', 'm2', 'v2', 'g2', 'be2']]
n1, n0 = W1.shape; n2 = W2.shape[0]; r = int(A['rank'][0]); gate = float(A['gate'][0])
Sigma = np.load('/work/Sigma.npy')
SQ2PI = np.sqrt(2 * np.pi)
phi = lambda x: np.exp(-0.5 * x * x) / SQ2PI
Q = lambda x: 0.5 * erfc(x / np.sqrt(2))
mrelu = lambda a: phi(a) - a * Q(a)
vrelu = lambda a: (1 + a * a) * Q(a) - a * phi(a) - mrelu(a) ** 2

def cov_formula(ai, ak, rho, K):
    x, w = np.polynomial.legendre.leggauss(K); xg = 0.5 * (x + 1); wg = 0.5 * w
    rho = np.clip(rho, -1.0, 1.0)
    tm = np.arcsin(rho)
    th = tm[:, None] * xg[None, :]
    s = np.sin(th); c2 = np.cos(th) ** 2
    ai_ = ai[:, None]; ak_ = ak[:, None]
    f = (rho[:, None] - s) * np.exp(-(ai_ * ai_ + ak_ * ak_ - 2 * ai_ * ak_ * s) / (2 * c2))
    return rho * Q(ai) * Q(ak) + tm * (f @ wg) / (2 * np.pi)

def cov_h(Sig, K=400):
    S = W1 @ Sig @ W1.T
    d = np.diag(S).copy()
    iu, ku = np.triu_indices(n1, 1)
    rho = S[iu, ku] / np.sqrt(d[iu] * d[ku])
    sig = g1 * np.sqrt(d / v1)
    a = -be1 / sig
    C = np.zeros((n1, n1))
    C[iu, ku] = sig[iu] * sig[ku] * cov_formula(a[iu], a[ku], rho, K)
    C = C + C.T
    C[np.diag_indices(n1)] = sig ** 2 * vrelu(a)
    Eh = sig * mrelu(a)
    return C, Eh, rho, d

C, Eh, rho, d = cov_h(Sigma)
print("d/v1-1 max:", np.abs(d / v1 - 1).max(), " |rho| max: %.5f  median: %.4f" % (np.abs(rho).max(), np.median(np.abs(rho))))
ec = np.linalg.eigvalsh(C)[::-1]
print("eig Cov(h):", np.array2string(ec, precision=5, max_line_width=160))
D = g2 / np.sqrt(v2)
M = D[:, None] * W2                      # y = M h + const
Cy = M @ C @ M.T
print("diag Cov(y) vs g2^2: max rel diff", np.abs(np.diag(Cy) / g2 ** 2 - 1).max())
lam, E = np.linalg.eigh(Cy); lam = lam[::-1]; E = E[:, ::-1]
tot = lam.sum()
print("trace Cov(y) = %.6f, sum g2^2 = %.6f" % (tot, (g2 ** 2).sum()))
print("eigs Cov(y) (top 20):", np.round(lam[:20], 5))
print("tail fraction for ranks 8..16:", {k: round(float(lam[k:].sum() / tot), 6) for k in range(8, 17)})
print("gate:", gate, " optimum at rank 12:", lam[r:].sum() / tot, " ratio gate/opt:", gate / (lam[r:].sum() / tot))

def pred_err(UV):
    R = M - D[:, None] * UV
    return np.trace(R @ C @ R.T) / tot      # with mean-matching bias

Er = E[:, :r]
U = Er / D[:, None]
V = Er.T @ M
b = b2 + (W2 - U @ V) @ Eh
print("predicted error of PCA candidate:", pred_err(U @ V))
# baselines (weights only)
u, s, vt = np.linalg.svd(W2, full_matrices=False)
print("plain SVD(W2) rank-12 predicted error:", pred_err((u[:, :r] * s[:r]) @ vt[:r]))
u, s, vt = np.linalg.svd(M, full_matrices=False)
print("SVD(D W2) rank-12 predicted error:", pred_err(((u[:, :r] * s[:r]) @ vt[:r]) / D[:, None]))
# identity-law baseline: Sigma = alpha*I
alpha = np.sum(v1 * np.sum(W1 ** 2, 1)) / np.sum(np.sum(W1 ** 2, 1) ** 2)
C_id, _, _, _ = cov_h(alpha * np.eye(n0))
lam_i, E_i = np.linalg.eigh(M @ C_id @ M.T); E_i = E_i[:, ::-1][:, :r]
print("isotropic-law PCA rank-12 predicted error (under true law):", pred_err((E_i / D[:, None]) @ (E_i.T @ M)))
# diagonal Cov(h) baseline (ignores correlations)
C_dg = np.diag(np.diag(C))
lam_d, E_d = np.linalg.eigh(M @ C_dg @ M.T); E_d = E_d[:, ::-1][:, :r]
print("diag-Cov(h) PCA rank-12 predicted error (under true law):", pred_err((E_d / D[:, None]) @ (E_d.T @ M)))

print("max|U| %.4g max|V| %.4g max|b| %.4g  rank(UV)=%d" % (np.abs(U).max(), np.abs(V).max(), np.abs(b).max(), np.linalg.matrix_rank(U @ V)))
np.savez('/work/answer.npz', U=U.astype(np.float64), V=V.astype(np.float64), b=b.astype(np.float64))
np.save('/work/C.npy', C); np.save('/work/Eh.npy', Eh)
chk = np.load('/work/answer.npz')
print({k: (chk[k].shape, chk[k].dtype) for k in chk.files})

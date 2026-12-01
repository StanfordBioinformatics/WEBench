# WHY: Compute (from weights + analytic autocovariance of the stated input law) the stationary covariance of the 15-state filter, do input-weighted balanced truncation to 14 states, and evaluate the expected readout error analytically (no network is run).
import numpy as np, scipy.linalg as sla
np.set_printoptions(precision=4, suppress=True, linewidth=220)
R_ = np.load('/work/red.npz'); Mr, Nr, CA, CB = R_['Mr'], R_['Nr'], R_['CA'], R_['CB']
n = Mr.shape[0]
# ---- analytic autocovariance of the input law (stationary approximation), lags 0..Lmax
Lmax = 60
Rx = np.zeros((Lmax + 1, 8, 8))
v_ctrl = (64 * 65 / 3) / 4096.0
Ls = np.arange(8, 49); EL = Ls.mean()
for tau in range(Lmax + 1):
    rho = np.clip(Ls - tau, 0, None).mean() / EL
    for ch in range(3):
        Rx[tau, ch, ch] = v_ctrl * rho
ks = np.arange(16, 65); v_w = (ks * (ks + 1) / 3).mean() / 4096.0
for ch in range(3, 6):
    Rx[0, ch, ch] = v_w
ka = np.arange(32, 65); Ea2 = ((ka / 64.0) ** 2).mean()
same = {0: 2.0, 1: 1.0, 2: 1.0 / 3.0}
for tau in range(3):
    pp = same[tau] / 25.0
    Rx[tau, 6, 6] = Ea2 * pp; Rx[tau, 7, 7] = 0.75 * Ea2 * pp; Rx[tau, 6, 7] = Rx[tau, 7, 6] = 0.25 * Ea2 * pp
print("channel variances:", np.diag(Rx[0]))
np.save('/work/Rx.npy', Rx)
def statcov(M, N, Rl):
    # stationary covariance of eta_t = M eta_{t-1} + N x_t for zero-mean stationary x with autocov Rl[tau] (symmetric)
    P = sla.solve_discrete_lyapunov(M, N @ Rl[0] @ N.T)
    Mt = np.eye(M.shape[0])
    for tau in range(1, Rl.shape[0]):
        Mt = M @ Mt
        if np.abs(Rl[tau]).max() == 0: continue
        X = sla.solve_discrete_lyapunov(M, N @ Rl[tau] @ N.T)
        P = P + X @ Mt.T + Mt @ X
    return P
N8 = Nr[:, :8]; d = Nr[:, 8]
Px = statcov(Mr, N8, Rx)
mu = np.linalg.solve(np.eye(n) - Mr, d)
C = np.vstack([CA, CB])
rowsA_gate = slice(0, 48); rowsA_V = slice(48, 52); rowsB_gate = slice(52, 94); rowsB_V = slice(94, 98)
sig_rms = np.sqrt(np.einsum('ij,jk,ik->i', C, Px, C))
print("readout RMS (zero-mean part): A gate rows min/med/max %.3f %.3f %.3f | A V rows %s | B gate rows %.3f %.3f %.3f | B V rows %s" % (
    sig_rms[rowsA_gate].min(), np.median(sig_rms[rowsA_gate]), sig_rms[rowsA_gate].max(), sig_rms[rowsA_V], sig_rms[rowsB_gate].min(), np.median(sig_rms[rowsB_gate]), sig_rms[rowsB_gate].max(), sig_rms[rowsB_V]))
print("steady-state mean readout C mu: max abs %.3f ; A V rows %s ; B V rows %s" % (np.abs(C @ mu).max(), (C @ mu)[rowsA_V], (C @ mu)[rowsB_V]))
print("eigs of Px:", np.sort(np.linalg.eigvalsh(Px))[::-1])
def bt(M, Pc, Wo, r):
    Lc = np.linalg.cholesky(Pc + 1e-30 * np.eye(len(Pc))); Lo = np.linalg.cholesky(Wo)
    Uu, s, Vt = np.linalg.svd(Lo.T @ Lc)
    Tr = Lc @ Vt[:r].T / np.sqrt(s[:r])       # right projection (n x r)
    Tl = Lo @ Uu[:, :r] / np.sqrt(s[:r])      # left projection (n x r), Tl^T Tr = I
    return Tl, Tr, s
def err_eval(Tl, Tr, tag):
    Mh = Tl.T @ Mr @ Tr; Nh = Tl.T @ N8; Ch = C @ Tr
    Mj = sla.block_diag(Mr, Mh); Nj = np.vstack([N8, Nh]); Cj = np.hstack([C, -Ch])
    Pj = statcov(Mj, Nj, Rx)
    e = np.sqrt(np.clip(np.einsum('ij,jk,ik->i', Cj, Pj, Cj), 0, None))
    dh = Tl.T @ d; muh = np.linalg.solve(np.eye(len(Mh)) - Mh, dh)
    em = C @ mu - Ch @ muh
    print("[%s] spectral radius %.5f | RMS err: A gate rows med/max %.4f %.4f | A V rows %s | B gate rows med/max %.4f %.4f | B V rows %s" % (tag, np.abs(np.linalg.eigvals(Mh)).max(),
          np.median(e[rowsA_gate]), e[rowsA_gate].max(), e[rowsA_V], np.median(e[rowsB_gate]), e[rowsB_gate].max(), e[rowsB_V]))
    print("      steady-state mean err: gate max %.4f | A V %s | B V %s" % (np.abs(em[np.r_[0:48, 52:94]]).max(), em[rowsA_V], em[rowsB_V]))
    return e
Wo = sla.solve_discrete_lyapunov(Mr.T, C.T @ C)
Wc_white = sla.solve_discrete_lyapunov(Mr, N8 @ N8.T)
Tl, Tr, s = bt(Mr, Wc_white, Wo, 14); print("white HSV:", s); e1 = err_eval(Tl, Tr, "white BT 14")
Tl, Tr, s = bt(Mr, Px, Wo, 14); print("input-law-weighted HSV:", s); e2 = err_eval(Tl, Tr, "law-weighted BT 14")
Tl, Tr, s = bt(Mr, Px + np.outer(mu, mu), Wo, 14); print("law-weighted + mean HSV:", s); e3 = err_eval(Tl, Tr, "law-weighted+mean BT 14")
for r in [13, 12]:
    Tl, Tr, s = bt(Mr, Px, Wo, r); err_eval(Tl, Tr, "law-weighted BT %d" % r)

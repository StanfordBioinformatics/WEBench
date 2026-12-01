# WHY: Build 44-unit candidates from the stated design: 14-state balanced truncation of the shared filter (Gramians from weights + analytic input-law covariance); cand2 additionally uses the analytically optimal readout (least squares on weight-derived stationary second moments, no network data).
import numpy as np, scipy.linalg as sla, sys
sys.path.insert(0, '/work'); import build
np.set_printoptions(precision=4, suppress=True, linewidth=220)
R = np.load('/work/red.npz'); Mr, Nr, CA, CB = R['Mr'], R['Nr'], R['CA'], R['CB']
Rx = np.load('/work/Rx.npy'); n = 15
N8 = Nr[:, :8]; d = Nr[:, 8]
Px = build.statcov(Mr, N8, Rx); mu = np.linalg.solve(np.eye(n) - Mr, d)
Ptot = Px + np.outer(mu, mu)
C = np.vstack([CA, CB]); Wo = sla.solve_discrete_lyapunov(Mr.T, C.T @ C)
Tl, Tr, s = build.bt(Ptot, Wo, 14)
Mh = Tl.T @ Mr @ Tr; Nh = Tl.T @ N8; dh = Tl.T @ d
def joint_moment(Mh, Nh, dh):
    Mj = sla.block_diag(Mr, Mh); Nj = np.vstack([N8, Nh]); dj = np.concatenate([d, dh])
    Pj = build.statcov(Mj, Nj, Rx); muj = np.linalg.solve(np.eye(len(Mj)) - Mj, dj)
    return Pj, muj
Pj, muj = joint_moment(Mh, Nh, dh)
Sj = Pj + np.outer(muj, muj)
def report(Ch, tag):
    Cj = np.hstack([C, -Ch])
    e = np.sqrt(np.clip(np.einsum('ij,jk,ik->i', Cj, Pj, Cj), 0, None)); em = Cj @ muj
    print("[%s] RMS err gate rows A med/max %.4f %.4f, B med/max %.4f %.4f | V rows A %s B %s | mean err max %.5f | total sq err %.6f" % (
        tag, np.median(e[:48]), e[:48].max(), np.median(e[52:94]), e[52:94].max(), e[48:52], e[94:98], np.abs(em).max(), (e ** 2).sum() + (em ** 2).sum()))
Ch1 = C @ Tr
report(Ch1, "cand1 BT readout")
S12 = Sj[:n, n:]; S22 = Sj[n:, n:]
Ch2 = C @ S12 @ np.linalg.inv(S22)
report(Ch2, "cand2 optimal readout")
print("relative change of readout:", np.linalg.norm(Ch2 - Ch1) / np.linalg.norm(Ch1))
scale = np.sqrt(np.diag(S22))
print("reduced-state RMS (pred):", scale, " sqrt(s):", np.sqrt(s[:14]))
c1 = build.assemble(W, Mh, Nh, dh, Ch1[:52], Ch1[52:], scale)
c2 = build.assemble(W, Mh, Nh, dh, Ch2[:52], Ch2[52:], scale)
build.save('/work/cand1.npz', c1); build.save('/work/cand2.npz', c2)
np.savez('/work/red14.npz', Mh=Mh, Nh=Nh, dh=dh, Ch1=Ch1, Ch2=Ch2, scale=scale, Tl=Tl, Tr=Tr)
for k, v in c1.items(): print(k, v.shape, "absmax %.4g" % np.abs(v).max())
print("eigs of reduced M:", np.round(np.linalg.eigvals(Mh), 4))

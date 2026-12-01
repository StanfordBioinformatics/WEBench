# WHY: Build variant G: same as F except that, on the core source-active units (activation fraction > 2/3), each target row is mapped affinely (rank-preserving) so that its mean and standard deviation on those units equal the reference taken from its group's three restored source rows (weights-only amplitudes; measured support only decides which units). Elsewhere G equals F.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sf = np.load('/work/support_fracs.npz'); aA = sf['aA']; aB = sf['aB']
bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']; Fp = np.load('/work/F_parts.npz'); WF = Fp['WF']; bF = Fp['bF']
WG = WF.copy()
for t, srcs, a in ((3, [2,8,10], aA), (6, [5,9,11], aB)):
    core = a > 0.67
    m_ref = np.mean([W2n[c, core].mean() for c in srcs]); s_ref = np.sqrt(np.mean([W2n[c, core].var() for c in srcs]))
    m_t = fc2_w[t, core].mean(); s_t = fc2_w[t, core].std()
    WG[t, core] = m_ref + (fc2_w[t, core] - m_t)*(s_ref/s_t)
    print("target %d: core n=%d, given mean %.4f std %.4f -> reference mean %.4f std %.4f (factor %.2f); F row on core: mean %.4f" % (t, core.sum(), m_t, s_t, m_ref, s_ref, s_ref/s_t, WF[t, core].mean()))
print("row norms F:", np.round(np.linalg.norm(WF, axis=1), 3), "\nrow norms G:", np.round(np.linalg.norm(WG, axis=1), 3))
print("row std   G:", np.round(WG.std(1), 4))
V2 = np.hstack([WG - fc2_w, (bF - fc2_b)[:, None]])
np.savez('/work/G.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/G_parts.npz', WG=WG, bG=bF)
print("saved G")

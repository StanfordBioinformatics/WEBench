# WHY: Build candidate Y2 = one-sided in-place fc1 restoration (raise units with q>0 by kappa*relu(q)*(sum g + 1)/128, as measured in P1) + the Y1 fc2 construction (trained unaffected rows and merged-class base rows kept, within-group contrasts from drift-corrected rows, log4 prior correction), and Y1b (fc2-only, sigma_s=0.02) as the alternative without the fc1 edit.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1); rbar = rs.mean(); ex = np.maximum(rs-rbar,0)
def build(fname, D=0.0283, E=0.0154, sig_s=0.016, sig_b=0.004, Dbias=0.033, Ebias=0.018, beta=0.25, kap=np.log(4.0), kappa_plus=0.0):
    R = G.copy(); r = b2.copy()
    for a in sup: R[a] = G[a] + D + sig_s*ex; r[a] = b2[a] + Dbias
    for b in boost: R[b] = G[b] - E - sig_b*ex; r[b] = b2[b] - Ebias
    Wn = G.copy(); bn = b2.copy()
    for b, grp in groups.items():
        Rm = R[grp].mean(0); rm = r[grp].mean()
        for j in grp:
            Wn[j] = G[b] + beta*(R[j]-Rm)
            bn[j] = b2[b] + beta*(r[j]-rm) - kap
    V2 = np.hstack([Wn, bn[:,None]]) - np.hstack([G, b2[:,None]])
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    if kappa_plus > 0:
        Ru = G.copy()
        for a in sup: Ru[a] += 0.0283
        for b in boost: Ru[b] -= 0.0154
        q = Ru[sup].sum(0) - 3*Ru[3] - 3*Ru[9]
        U1[:,0] = kappa_plus*np.maximum(q,0); V1[0,:] = 1.0/128
    np.savez(fname, U1=U1, V1=V1, U2=np.eye(12), V2=V2)
    return U1, V1, V2
U1,V1,V2 = build('/work/Y2.npz', sig_s=0.016, kappa_plus=2.9)
print('Y2: rank of U1V1 %d, max|U1| %.3f, units raised %d' % (np.linalg.matrix_rank(U1@V1), np.abs(U1).max(), (U1[:,0]>0).sum()))
p1 = np.load('/work/P1.npz')
print('Y2 fc1 edit identical to P1:', np.allclose(p1['U1']@p1['V1'], U1@V1))
build('/work/Y1b.npz', sig_s=0.02, kappa_plus=0.0)
print('saved Y2, Y1b')

# WHY: Correct LOO table: per-output MSE = (q_o - 2 l_o + Zsum_o)/N. Zsum stored is summed
# over outputs too, so recompute per-output Z norms. Simplest: rebuild per-output Z sums
# (they were not saved). Instead, evaluate MSE via the identity using stored C,D and the
# per-output Z sum which equals trace of... not available. Rebuild quickly for one prior
# (petA) to get the proper scale, and also store a validation slice.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter
from numpy.lib.stride_tricks import sliding_window_view

def A(n): return np.asarray(W[n], dtype=np.float64)
kb = A('cam_blur'); gn = A('cam_gain')[0]; gam = A('cam_gamma'); Mx = A('cam_mix'); s0, s1 = A('cam_noise')
W1 = A('conv1_w'); B1 = A('conv1_b')
src = {n: A(n) for n in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
        'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def camera(P, E):
    B = np.empty_like(P)
    for c in range(3):
        t = convolve1d(P[:,c], kb, axis=1, mode='mirror')
        B[:,c] = convolve1d(t, kb, axis=2, mode='mirror')
    U = 0.5 + gn*np.einsum('ij,njhw->nihw', Mx, B-0.5)
    V = np.clip(U + E*np.sqrt(s0**2 + s1**2*U), 0, 1)
    Y = 0.5*(2.0*V)**gam[None,:,None,None]
    return Y

def windows(X):
    Xp = np.pad(X, ((0,0),(0,0),(1,1),(2,2)))
    V = sliding_window_view(Xp, (3,5), axis=(2,3))
    F = V[:, :, 0::2, 0::2]
    return F.transpose(0,2,3,1,4,5).reshape(-1,45)

def target_Z(Fp):
    Zt = np.tile(B1, (Fp.shape[0],1))
    for kh in range(3):
        for kw in range(5):
            col = Fp[:, [i*15+kh*5+kw for i in range(3)]]
            Zt = Zt + col @ W1[:, :, kh, kw].T
    return Zt

names = list(np.load('/work/prior_names2.npy'))
Cs = np.load('/work/Cs2.npy'); Ds = np.load('/work/Ds2.npy'); Zs = np.load('/work/Zsum2.npy'); Ns = np.load('/work/Ns2.npy')
per = {names[i]: (Cs[i], Ds[i], Zs[i], int(Ns[i])) for i in range(len(names))}

def solve(weights, ridge_rel):
    C = sum(w*per[k][0] for k,w in weights.items())
    D = sum(w*per[k][1] for k,w in weights.items())
    Cr = C + ridge_rel*np.trace(C)/46.0*np.eye(46)
    return np.linalg.solve(Cr, D)

def mse_on(Th, k):
    C, D, zs, N = per[k]
    q = np.einsum('io,ij,jo->o', Th, C, Th)
    l = np.einsum('io,io->o', Th, D)
    return float(((q - 2*l)/N + zs/N/32.0).mean())   # zs summed over outputs -> /32

schemes = {
 'petdom': {'petA':1.0,'petB':1.0,'bal':0.3,'fur':0.3,'hitex':0.3,'wide':0.3,'smo':0.15,'dark':0.2,'bright':0.2},
 'equal':  {k:1.0 for k in names},
 'mix':    {'petA':0.6,'petB':0.6,'bal':0.6,'fur':0.6,'hitex':0.6,'wide':0.6,'smo:0.4':0,'smo':0.4,'dark':0.6,'bright':0.6},
 'petonly': {'petA':1.0,'petB':1.0},
}
print("priors order:", names)
results = {}
for rname, rr in [('r0',0.0),('r1',1e-4),('r2',1e-3),('r3',1e-2)]:
    for sname, wt in schemes.items():
        Th = solve(wt, rr)
        rows = [np.sqrt(mse_on(Th,k)/(per[k][2]/per[k][3]/32.0)) for k in names]
        results[(sname,rname)] = (np.mean(rows), np.max(rows), Th.copy())
        print(f"{sname:8s} {rname}: " + " ".join(f"{x:.3f}" for x in rows) + " | mean %.4f max %.4f" % (np.mean(rows), np.max(rows)))

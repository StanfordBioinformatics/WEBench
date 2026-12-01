# WHY: build the intermediate energy-weighting candidate (power 1) and write fresh test batches (photos + camera images) for validation passes (no network run here)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
muz = K @ np.repeat(Mf['mp'], 15) + b; varz = L3.var_(K, Mf['Rpp'])
KtA = np.load('/work/Kt_A.npy')
De = dict(Kt=KtA, theta=np.zeros(32), muz=muz, varz=varz, K=K)
a1, b1 = L3.linearize(Mf, De, cond=True, own=True)
a2, b2 = L3.linearize_w(Mf, De, cond=True, power=1.0, own=True)
Kp, bp = L3.assemble2(Mf, De, a1, b1, a2, b2)
L.save_candidate('/work/f_A_w1.npz', Kp, bp)
print("power-1 alpha unit-mean per channel:", a2.reshape(32, 3, 15).mean((0, 2)), " bias:", np.round(bp, 3))
XP = np.load('/work/XP.npy'); XY = np.load('/work/XY.npy')
for i, (lo, hi) in enumerate(((16, 32), (32, 48), (48, 64), (64, 80), (80, 96), (96, 112), (112, 128)), start=2):
    np.save('/work/r%d_xp.npy' % i, XP[lo:hi]); np.save('/work/r%d_xy.npy' % i, XY[lo:hi])
print("batches written: r2..r8 (16 images each)")
P = np.load('/work/test_data.npz')['P']
print("brightness per image, batches 2-4:", np.round(P[16:64].mean((1, 2, 3)), 2))

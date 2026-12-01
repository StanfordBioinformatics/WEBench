# WHY: build the intermediate-gain candidate with the brightness-dependent threshold term (leak of the statistical linearisation) scaled by a factor xi=2, for comparison with xi=1 (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
muz = K @ np.repeat(Mf['mp'], 15) + b; varz = L3.var_(K, Mf['Rpp'])
KtA = np.load('/work/Kt_A.npy')
De = dict(Kt=KtA, theta=np.zeros(32), muz=muz, varz=varz, K=K)
a1, b1 = L3.linearize(Mf, De, cond=True, own=True)
def build(power, xi):
    a2, b2 = L3.linearize_w(Mf, De, cond=True, power=power, own=True)
    a2m = np.repeat(a2.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45)
    b2m = np.repeat(b2.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45)
    return L3.assemble2(Mf, De, a1, b1, a2m + xi*(a2-a2m), b2m + xi*(b2-b2m))
Kp1, bp1 = build(1.0, 1.0)
print("check w1 reproduction:", np.abs(Kp1.reshape(32, 3, 3, 5) - np.load('/work/f_A_w1.npz')['conv1_w']).max())
Kp2, bp2 = build(1.0, 2.0); L.save_candidate('/work/f_A_w1x2.npz', Kp2, bp2)
Kp0, bp0 = build(1.0, 0.0); L.save_candidate('/work/f_A_w1x0.npz', Kp0, bp0)
Kdc = np.repeat(KtA.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45)
dy_dxp = np.array([0.264, 0.559, 0.534])     # approx d y_c / d x_p for grey at mid level (kappa*g*rowsum), for reporting only
for nm, Kp, bp in (('xi=0', Kp0, bp0), ('xi=1', Kp1, bp1), ('xi=2', Kp2, bp2)):
    leak = (Kp.reshape(32, 3, 15).sum(2) - Kp0.reshape(32, 3, 15).sum(2)) @ dy_dxp
    print(nm, " AC-part luminance sensitivity added by the leak (per unit x_p), per unit:", leak, "\n     bias:", bp)

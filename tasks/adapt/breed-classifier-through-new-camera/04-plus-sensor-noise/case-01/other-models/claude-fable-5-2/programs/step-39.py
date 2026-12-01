# WHY: correct the conditional statistical linearisation for the full camera: condition each unit's affine fit of the inverse gamma on its own v-domain target response (design filter on blurred+noisy sensor signal) being active; rebuild candidates (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
s = open('/work/camlib3.py').read()
if 'own=False' not in s:
    s = s.replace("def linearize(Mo, De, cond=True, nt=121, nh=41, zthr=0.0):", "def linearize(Mo, De, cond=True, nt=121, nh=41, zthr=0.0, own=False):")
    s = s.replace("    cz = K @ Rpv                      # Cov(z_k, v_j)\n",
                  "    cz = K @ Rpv                      # Cov(z_k, v_j)\n    if own:                           # condition on the unit's own v-domain target response Kt.(v-mv)+muz-theta\n        Kt = De['Kt']; cz = Kt @ Rvv; sdz = np.sqrt(var_(Kt, Rvv)); muz = De['muz'] - De['theta']\n")
    open('/work/camlib3.py', 'w').write(s)
import importlib, camlib as L, camlib3 as L3
importlib.reload(L3)
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
muz = K @ np.repeat(Mf['mp'], 15) + b; varz = L3.var_(K, Mf['Rpp'])
KtA = np.load('/work/Kt_A.npy'); KtU = np.load('/work/Kt_x3_unit.npy')
for nm, Kt in (('A', KtA), ('U', KtU)):
    De = dict(Kt=Kt, theta=np.zeros(32), muz=muz, varz=varz, K=K)
    al0, be0 = L3.linearize(Mf, De, cond=True, own=False)
    al1, be1 = L3.linearize(Mf, De, cond=True, own=True)
    Kp0, bp0 = L3.assemble(Mf, De, al0, be0); Kp1, bp1 = L3.assemble(Mf, De, al1, be1)
    L.save_candidate('/work/f_%s_cond2.npz' % nm, Kp1, bp1)
    print(nm, ": alpha (own) range per channel R [%.2f,%.2f] G [%.2f,%.2f] B [%.2f,%.2f]   (source-conditioned: R [%.2f,%.2f] G [%.2f,%.2f] B [%.2f,%.2f])" % (
        al1[:, :15].min(), al1[:, :15].max(), al1[:, 15:30].min(), al1[:, 15:30].max(), al1[:, 30:].min(), al1[:, 30:].max(),
        al0[:, :15].min(), al0[:, :15].max(), al0[:, 15:30].min(), al0[:, 15:30].max(), al0[:, 30:].min(), al0[:, 30:].max()))
    print("   rel change |Kp1-Kp0|/|Kp0| per unit:", np.linalg.norm(Kp1-Kp0, axis=1)/np.linalg.norm(Kp0, axis=1))
    print("   DC sums per y-channel (own - source-cond), first 6 units:\n", (Kp1-Kp0).reshape(32, 3, 15).sum(2)[:6])
    print("   bias own:", bp1, "\n   bias src-cond:", bp0)

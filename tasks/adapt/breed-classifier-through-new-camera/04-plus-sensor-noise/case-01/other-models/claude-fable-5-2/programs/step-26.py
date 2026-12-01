# WHY: score the no-gamma diagnostic (pass 13) against the other blur/noise results, and compute per-unit DC/AC variance shares and response-noise levels (analytic, from weights + prior) to guide the coring design
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=2, suppress=True, linewidth=230)
ref = np.load('/work/pass_1.npz')['source__outputs']; t = ref.argmax(1)
def score(name, out):
    agree = out.argmax(1) == t
    d = (out-ref); d = d - d.mean(1, keepdims=True)
    relc = np.linalg.norm(d, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    dm = d.mean(0)
    resid = np.linalg.norm(d - dm, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    print("%-15s agree %2d/16  centred rel %.3f (median %.3f; after removing mean drift %.3f)  drift:" % (name, agree.sum(), relc.mean(), np.median(relc), resid.mean()), (out-ref).mean(0))
    print("        rel/img:", relc)
score('t1_pse_noGamma', np.load('/work/pass_13.npz')['t1_pse_lin__outputs'])
score('pse(ideal)', np.load('/work/pass_3.npz')['source__outputs'])
score('wiener(ideal)', np.load('/work/pass_2.npz')['source__outputs'])
score('gam_cond', np.load('/work/pass_8.npz')['g_cond__outputs'])
score('pse_cond', np.load('/work/pass_12.npz')['e_pse_cond__outputs'])
score('vmac_cond', np.load('/work/pass_9.npz')['d_vmac_cond__outputs'])
score('vmac_cond_core', np.load('/work/pass_11.npz')['d_vmac_cond_core__outputs'])
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45)
Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = K - Kdc
vz = L3.var_(K, Mf['Rpp']); vdc = L3.var_(Kdc, Mf['Rpp']); vac = L3.var_(Kac, Mf['Rpp'])
print("DC variance share per unit:", vdc/vz)
print("AC variance share per unit:", vac/vz)
print("source bias:", L.SRC['conv1_b'])
print("mean pre-activation muz:", K @ np.repeat(Mf['mp'], 15) + L.SRC['conv1_b'])
Qp = L3.pse_Q(pr, Mf, mode='pse'); Gp = Qp @ np.linalg.inv(Mf['Rvv'])
De = L3.vdesign(Mf, 'vmac', Gm=Gp)
print("pse design: response noise sd per unit:", np.sqrt(L3.var_(De['Kt'], Mf['Dn'])))
print("sd z per unit:", np.sqrt(vz))

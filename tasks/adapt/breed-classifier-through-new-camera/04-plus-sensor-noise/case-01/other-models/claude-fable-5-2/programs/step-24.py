# WHY: score pass 12 and build a diagnostic candidate for the camera WITHOUT gamma (PSE-window conv1 acting on the sensor signal v), to separate the blur/noise handling from the gamma handling (weights + camera equations only)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=2, suppress=True, linewidth=230)
ref = np.load('/work/pass_1.npz')['source__outputs']; t = ref.argmax(1)
def score(name, out):
    agree = out.argmax(1) == t
    d = (out-ref); d = d - d.mean(1, keepdims=True)
    relc = np.linalg.norm(d, axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    marg = out[np.arange(len(t)), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    print("%-15s agree %2d/16  centred rel %.3f (median %.3f)  drift:" % (name, agree.sum(), relc.mean(), np.median(relc)), (out-ref).mean(0))
    print("        rel/img:", relc, "\n        margin:", marg)
score('pse_cond', np.load('/work/pass_12.npz')['e_pse_cond__outputs'])
score('vmac_cond', np.load('/work/pass_9.npz')['d_vmac_cond__outputs'])
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
Qp = L3.pse_Q(pr, Mf, mode='pse'); Gp = Qp @ np.linalg.inv(Mf['Rvv'])
De = L3.vdesign(Mf, 'vmac', Gm=Gp)
Kt = De['Kt']; bp = De['muz'] - Kt @ np.repeat(Mf['mv'], 15)
L.save_candidate('/work/t1_pse_lin.npz', Kt, bp)
V = np.load('/work/test_data.npz')['V'][:16]
np.save('/work/r1_xv.npy', ((V-0.5)/0.25).astype(np.float32))
print("t1 bias:", bp)

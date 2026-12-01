# WHY: score the no-gamma diagnostics (passes 13-15) to compare the already-built blur/noise designs
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
ref = np.load('/work/pass_1.npz')['source__outputs']; t = ref.argmax(1)
def score(name, out):
    agree = out.argmax(1) == t
    d = (out-ref); d = d - d.mean(1, keepdims=True)
    nrm = np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    relc = np.linalg.norm(d, axis=1)/nrm
    dm = d.mean(0); resid = np.linalg.norm(d - dm, axis=1)/nrm
    marg = out[np.arange(len(t)), t] - np.max(np.where(np.eye(12)[t] > 0, -1e9, out), axis=1)
    print("%-22s agree %2d/16  centred rel %.3f (median %.3f; drift-removed %.3f)  drift:" % (name, agree.sum(), relc.mean(), np.median(relc), resid.mean()), (out-ref).mean(0))
    print("        rel/img:", relc, "\n        margin:", marg)
score('pse(ideal)', np.load('/work/pass_3.npz')['source__outputs'])
score('t1 pse window', np.load('/work/pass_13.npz')['t1_pse_lin__outputs'])
score('t2 pse border-aware', np.load('/work/pass_14.npz')['t2_pse_border__outputs'])
score('t3 pse border+bandeq', np.load('/work/pass_15.npz')['t3_pse_border_beq__outputs'])

# WHY: score pass 19 (Weber-weighted candidate) against the other full-camera candidates (comparison of already-built candidates)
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
    print("%-16s agree %2d/16  centred rel %.3f (median %.3f; drift-removed %.3f)  drift:" % (name, agree.sum(), relc.mean(), np.median(relc), resid.mean()), (out-ref).mean(0))
    print("        rel/img:", relc, "\n        margin:", marg)
score('f_A_weber', np.load('/work/pass_19.npz')['f_A_weber__outputs'])
score('f_A_cond', np.load('/work/pass_16.npz')['f_A_cond__outputs'])
score('vmac_cond', np.load('/work/pass_9.npz')['d_vmac_cond__outputs'])

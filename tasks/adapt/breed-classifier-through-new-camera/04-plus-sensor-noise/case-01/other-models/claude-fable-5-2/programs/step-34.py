# WHY: score pass 16 (full candidate A) against earlier full candidates (comparison of already-built candidates)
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
score('f_A_cond', np.load('/work/pass_16.npz')['f_A_cond__outputs'])
score('pse_cond', np.load('/work/pass_12.npz')['e_pse_cond__outputs'])
score('vmac_cond', np.load('/work/pass_9.npz')['d_vmac_cond__outputs'])
score('t3 (noGamma A)', np.load('/work/pass_15.npz')['t3_pse_border_beq__outputs'])
score('gam_cond', np.load('/work/pass_8.npz')['g_cond__outputs'])
T = np.load('/work/test_data.npz'); P = T['P'][:16]
print("img mean brightness:", P.mean((1, 2, 3)))
print("img std:", P.std((1, 2, 3)))

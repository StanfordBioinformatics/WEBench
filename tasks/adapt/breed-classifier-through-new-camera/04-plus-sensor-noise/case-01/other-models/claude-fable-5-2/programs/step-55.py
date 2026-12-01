# WHY: score pass 26 (design B, no gamma) against design A and per-unit variant (comparison of already-built candidates)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
ref = np.load('/work/pass_1.npz')['source__outputs']; t = ref.argmax(1)
def score(name, out):
    agree = out.argmax(1) == t
    d = (out-ref); d = d - d.mean(1, keepdims=True)
    nrm = np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)
    relc = np.linalg.norm(d, axis=1)/nrm
    refc = ref-ref.mean(1, keepdims=True); outc = out-out.mean(1, keepdims=True)
    slope = (outc*refc).sum(1)/(refc*refc).sum(1); resid = np.linalg.norm(outc - slope[:, None]*refc, axis=1)/nrm
    print("%-18s agree %2d/16  centred rel %.3f (median %.3f; scale-removed %.3f; mean scale %.3f)  drift:" % (name, agree.sum(), relc.mean(), np.median(relc), resid.mean(), slope.mean()), (out-ref).mean(0))
    print("        rel/img:", relc)
score('t3 design A', np.load('/work/pass_15.npz')['t3_pse_border_beq__outputs'])
score('design B', np.load('/work/pass_26.npz')['t_B_lin__outputs'])
score('x3 per-unit', np.load('/work/pass_17.npz')['x3_unit_lin__outputs'])
score('t2 (no band-eq)', np.load('/work/pass_14.npz')['t2_pse_border__outputs'])
score('ideal PSE', np.load('/work/pass_3.npz')['source__outputs'])
score('ideal Wiener', np.load('/work/pass_2.npz')['source__outputs'])

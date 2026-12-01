# WHY: score passes 17-18 (per-unit band equalisation; coring) against design A in the no-gamma setting (comparison of already-built candidates)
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
    # projection of each image's logit error on the "drift direction" seen in smoothing (wiener ideal drift)
    print("%-22s agree %2d/16  centred rel %.3f (median %.3f; drift-removed %.3f)  drift:" % (name, agree.sum(), relc.mean(), np.median(relc), resid.mean()), (out-ref).mean(0))
    print("        rel/img:", relc, "\n        margin:", marg)
    return d
dA = score('t3 design A', np.load('/work/pass_15.npz')['t3_pse_border_beq__outputs'])
dU = score('x3 per-unit eq', np.load('/work/pass_17.npz')['x3_unit_lin__outputs'])
dC = score('x2 coring .75', np.load('/work/pass_18.npz')['x2_core_lin__outputs'])
dW = np.load('/work/pass_2.npz')['source__outputs'] - ref; dW = dW - dW.mean(1, keepdims=True)
dP = np.load('/work/pass_3.npz')['source__outputs'] - ref; dP = dP - dP.mean(1, keepdims=True)
dT2 = np.load('/work/pass_14.npz')['t2_pse_border__outputs'] - ref; dT2 = dT2 - dT2.mean(1, keepdims=True)
# per-image correlation between error vectors of different designs: is the error mostly a common "smooth<->rough" direction?
def cosm(a, b): return (a*b).sum(1)/np.linalg.norm(a, axis=1)/np.linalg.norm(b, axis=1)
print("cos(err A, err wiener):", cosm(dA, dW))
print("cos(err C, err wiener):", cosm(dC, dW))
print("cos(err C, err A):", cosm(dC, dA))
print("cos(err U, err A):", cosm(dU, dA))
print("cos(err t2, err wiener):", cosm(dT2, dW))
# error of the midpoint between coring and A logits (just to see whether errors are opposite-signed along one axis)
print("rel err of average of A and C logits:", (np.linalg.norm(0.5*(dA+dC), axis=1)/np.linalg.norm(ref-ref.mean(1, keepdims=True), axis=1)).mean())

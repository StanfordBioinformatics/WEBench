# WHY: Analyse EXECUTE results for the second-layer-corrected candidate on batch 1 (pass 18) against cand2_vm (pass 14), the gamma-free diagnostic (pass 16) and the tone-only diagnostic (pass 17). Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
src = np.load('/work/pass_13.npz')['source__outputs']; pred = src.argmax(1)
def crms(o, s=src):
    e = o-s; e = e-e.mean(1,keepdims=True); return np.sqrt((e**2).mean(1))
def marg(o):
    return np.array([o[j,pred[j]]-np.max(np.delete(o[j],pred[j])) for j in range(16)])
runs = {'cand2_vm (cam)': np.load('/work/pass_14.npz')['cand2_vm__outputs'], 'cand3_vmK (cam)': np.load('/work/pass_18.npz')['cand3_vmK__outputs'],
        'diag2_lin_vm (no gamma)': np.load('/work/pass_16.npz')['diag2_lin_vm__outputs'], 'source on tone-only': np.load('/work/pass_17.npz')['source__outputs'],
        'blur-only lmmse': np.load('/work/pass_15.npz')['diag_lin_nonoise__outputs']}
print("source margins:", marg(src))
for k,o in runs.items():
    r = crms(o); e = o-src; ec = e-e.mean(1,keepdims=True)
    print("%-26s agree %2d/16  rms %.3f  class-shift rms %.3f  mean margin %.2f | per-image rms %s" % (k, (o.argmax(1)==pred).sum(), np.sqrt((r**2).mean()), np.sqrt((ec.mean(0)**2).mean()), marg(o).mean(), r))
    print("      margins:", marg(o))
a = runs['cand2_vm (cam)']-src; b = runs['cand3_vmK (cam)']-src; t = runs['source on tone-only']-src; l = runs['diag2_lin_vm (no gamma)']-src
c = lambda x: (x-x.mean(1,keepdims=True)).ravel()
print("corr(err vm, err tone-only) = %.2f ; corr(err vmK, err tone-only) = %.2f ; corr(err vmK, err no-gamma) = %.2f ; corr(err vm, err no-gamma) = %.2f" % (np.corrcoef(c(a),c(t))[0,1], np.corrcoef(c(b),c(t))[0,1], np.corrcoef(c(b),c(l))[0,1], np.corrcoef(c(a),c(l))[0,1]))
print("class shift vmK:", (b-b.mean(1,keepdims=True)).mean(0))

# WHY: Analyse saved EXECUTE results (passes 1-7) on batch 0: agreement, centred RMS logit error, systematic per-class shift for each pre-built candidate. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=170)
src = np.load('/work/pass_1.npz')['source__outputs']; pred = src.argmax(1)
def report(name, out, src=src):
    pred = src.argmax(1)
    agree = out.argmax(1)==pred; err = out-src; errc = err-err.mean(1,keepdims=True)
    m = np.array([out[j,pred[j]]-np.max(np.delete(out[j],pred[j])) for j in range(len(out))])
    sh = errc.mean(0)
    resid = errc - sh
    # error along the decision-relevant direction: change of margin vs source margin
    ms = np.array([src[j,pred[j]]-np.max(np.delete(src[j],pred[j])) for j in range(len(out))])
    print("%-16s agree %2d/%d  rms centred err %.3f  (systematic class-shift rms %.3f, residual rms %.3f)  mean margin %.2f (src %.2f)  min margin %.2f" % (name, agree.sum(), len(out), np.sqrt((errc**2).mean()), np.sqrt((sh**2).mean()), np.sqrt((resid**2).mean()), m.mean(), ms.mean(), m.min()))
    return sh
for i in range(2,8):
    d = np.load('/work/pass_%d.npz'%i); k = d.files[0]
    sh = report(k.replace('__outputs',''), d[k]); print("      class shift:", sh)

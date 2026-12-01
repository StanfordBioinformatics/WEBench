# WHY: Analyse saved EXECUTE results (passes 1-5): agreement, logit RMS error and margins per condition, to decide which camera stage dominates the mismatch. Only EXECUTE outputs are analysed; no network is run.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=170)
P = {}
for i in range(1,6):
    d = np.load('/work/pass_%d.npz'%i)
    for k in d.files: P[i] = (k, d[k])
    print(i, P[i][0], P[i][1].shape)
src = P[1][1]; pred = src.argmax(1)
srt = np.sort(src,1); print("source pred", pred, "\nsource margins", srt[:,-1]-srt[:,-2])
for i in range(2,6):
    name, out = P[i]
    agree = out.argmax(1)==pred
    err = out-src
    errc = err-err.mean(1,keepdims=True)
    # margin of the source class in candidate: logit[src class] - max other
    m = np.array([out[j,pred[j]]-np.max(np.delete(out[j],pred[j])) for j in range(16)])
    print("%-28s agree %2d/16  rms logit err %.3f  rms centred err %.3f  mean cand margin of src class %.2f  min %.2f" % (name, agree.sum(), np.sqrt((err**2).mean()), np.sqrt((errc**2).mean()), m.mean(), m.min()))
    print("    per-image centred rms err:", np.sqrt((errc**2).mean(1)))
    print("    mean logit shift per class:", err.mean(0))

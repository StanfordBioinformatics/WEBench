# WHY: out-of-sample check of candidate C7 on the 64 fresh scene probes: top-2 margin distortion and decision agreement with the source's (tempered) pair log-sum-exp decisions (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in range(28, 32)], 0)
C7 = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q75__outputs'] for p in range(32, 36)], 0)
idx = np.arange(64)
print("fresh probes: per-input logit std %.2f; top breeds:" % Zs.std(1).mean(), np.bincount(Zs.argmax(1), minlength=20))
for T in [1.0, 2.0, 3.0]:
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]
    m = ref[idx, w] - ref[idx, r]
    dlt = (C7[idx, w] - C7[idx, r]) - m
    keep = C7.argmax(1) == w
    big = m > 0.5
    macro = np.mean([keep[w == c].mean() for c in range(10) if (w == c).any()])
    print("T=%.0f: C7 rms %.2f mean %+.2f | keep %d/64 (conf %d/%d) | macro keep %.3f | ref class counts %s | C7 counts %s" % (T, np.sqrt((dlt**2).mean()), dlt.mean(), keep.sum(), keep[big].sum(), big.sum(), macro, np.bincount(w, minlength=10), np.bincount(C7.argmax(1), minlength=10)))
    print("     per ref-winner class keep:", "  ".join("%s %d/%d" % (cn[c][:4], keep[w == c].sum(), (w == c).sum()) for c in range(10) if (w == c).any()))
    print("     per ref-winner class mean distortion:", "  ".join("%s %+.2f" % (cn[c][:4], dlt[w == c].mean()) for c in range(10) if (w == c).any()))
T = 1.0
ref = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
o = np.argsort(-ref, 1); w = o[:, 0]
m = ref[idx, w] - ref[idx, o[:, 1]]
for i in np.where(C7.argmax(1) != w)[0]:
    print("probe %2d: LSE->%-10s (margin %.2f)  C7->%-10s" % (i, cn[w[i]], m[i], cn[C7[i].argmax()]))

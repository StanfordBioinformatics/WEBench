# WHY: compare the pre-built candidates (C0 mean, C1 LDA, C4 theta=0.5, C7 theta=0.75, C3 theta=1) on the 64 scene probes by distortion of the source's top-2 merged margin and by decision agreement, for several reference temperatures (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C = {}
C['C0 mean'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C['C1 lda6'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C['C4 .50'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mid__outputs'] for p in range(20, 24)], 0)
C['C7 .75'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q75__outputs'] for p in range(24, 28)], 0)
C['C3 1.0'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
idx = np.arange(64)
print("%-5s" % "T" + "".join("  %-27s" % k for k in C))
for T in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]
    m = ref[idx, w] - ref[idx, r]
    out = []
    for k, v in C.items():
        dlt = (v[idx, w] - v[idx, r]) - m
        big = m > 0.5
        out.append("rms %.2f keep %2d (conf %2d/%2d)" % (np.sqrt((dlt**2).mean()), (v.argmax(1) == w).sum(), (v.argmax(1) == w)[big].sum(), big.sum()))
    print("%-5.1f" % T + "".join("  %-27s" % s for s in out))
for T in [1.0, 2.0]:
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]
    m = ref[idx, w] - ref[idx, r]
    print("T=%.0f per reference-winner class: n, mean top-2 distortion for " % T + " / ".join(C))
    for c in range(10):
        s = w == c
        if s.any():
            print("  %-11s n=%2d  " % (cn[c], s.sum()) + "  ".join("%+.2f" % (((v[idx, w] - v[idx, r]) - m)[s].mean()) for v in C.values()))
    print("T=%.0f class counts: ref " % T, np.bincount(w, minlength=10), "".join(" | %s %s" % (k, np.bincount(v.argmax(1), minlength=10)) for k, v in C.items()))

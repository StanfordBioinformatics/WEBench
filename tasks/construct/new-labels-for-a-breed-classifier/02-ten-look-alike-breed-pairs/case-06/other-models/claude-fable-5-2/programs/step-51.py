# WHY: class-balanced view of the candidate comparison on the 64 scene probes: per reference-winner class keep rate and its macro average, for reference temperatures 1, 2, 3 (analysis of returned outputs only)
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
for T in [1.0, 2.0, 3.0]:
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    w = ref.argmax(1)
    print("T=%.0f  per-class keep rate (rows: classes with n>0) for " % T + " / ".join(C))
    macro = {k: [] for k in C}
    for c in range(10):
        s = w == c
        if s.any():
            rates = [(v.argmax(1)[s] == c).mean() for v in C.values()]
            for k, rt in zip(C, rates):
                macro[k].append(rt)
            print("   %-11s n=%2d  " % (cn[c], s.sum()) + "  ".join("%.2f" % rt for rt in rates))
    print("   macro-average keep: " + "  ".join("%s %.3f" % (k, np.mean(macro[k])) for k in C))
    # per-class rms distortion (top-2), macro averaged
    o = np.argsort(-ref, 1); r = o[:, 1]; m = ref[idx, w] - ref[idx, r]
    line = []
    for k, v in C.items():
        dlt = (v[idx, w] - v[idx, r]) - m
        line.append("%s %.2f" % (k, np.mean([np.sqrt((dlt[w == c]**2).mean()) for c in range(10) if (w == c).any()])))
    print("   macro-average per-class rms top-2 distortion: " + "  ".join(line))

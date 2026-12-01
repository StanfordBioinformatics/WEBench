# WHY: compare pre-built candidates C7 (theta=0.75), C8 (theta=0.875), C3 (theta=1) on the first 64 scene probes: top-2 margin distortion, decision agreement with the source's tempered pair log-sum-exp, and per-class behaviour (analysis of EXECUTE-returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C = {'C7 .75': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q75__outputs'] for p in range(24, 28)], 0),
     'C8 .875': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q875__outputs'] for p in range(41, 45)], 0),
     'C3 1.0': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)}
print("max |returned C8 - mean(returned C7, returned C3)|: %.2e" % np.abs(C['C8 .875'] - (C['C7 .75'] + C['C3 1.0'])/2).max())
idx = np.arange(64)
for T in [1.0, 1.5, 2.0, 3.0]:
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]
    m = ref[idx, w] - ref[idx, r]
    line = []
    for k, v in C.items():
        dlt = (v[idx, w] - v[idx, r]) - m
        keep = v.argmax(1) == w
        big = m > 0.5
        macro = np.mean([keep[w == c].mean() for c in range(10) if (w == c).any()])
        line.append("%s: rms %.2f keep %d conf %d/%d macro %.3f K/S dist %+.2f keep %d/%d" % (k, np.sqrt((dlt**2).mean()), keep.sum(), keep[big].sum(), big.sum(), macro, dlt[w == 2].mean(), keep[w == 2].sum(), (w == 2).sum()))
    print("T=%.1f  " % T + " | ".join(line))
T = 2.0
ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]; m = ref[idx, w] - ref[idx, r]
print("T=2 per ref-winner class: n, keep C7/C8/C3, mean distortion C7/C8/C3")
for c in range(10):
    s = w == c
    if s.any():
        print("  %-11s n=%2d  keep " % (cn[c], s.sum()) + "/".join("%d" % (v.argmax(1)[s] == c).sum() for v in C.values()) + "   dist " + " / ".join("%+.2f" % (((v[idx, w] - v[idx, r]) - m)[s].mean()) for v in C.values()))
print("T=2 predicted-class counts: ref", np.bincount(w, minlength=10), "".join(" | %s %s" % (k, np.bincount(v.argmax(1), minlength=10)) for k, v in C.items()))

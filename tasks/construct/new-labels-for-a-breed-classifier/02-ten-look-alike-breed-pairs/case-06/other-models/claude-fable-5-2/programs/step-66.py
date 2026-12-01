# WHY: out-of-sample comparison of the two pre-built unit-wise candidates C7 (theta=0.75) and C3 (theta=1) on the 64 fresh scene probes, plus pooled statistics over both probe sets (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=230)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
ZsA = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
A = {'C7 .75': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q75__outputs'] for p in range(24, 28)], 0),
     'C3 1.0': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)}
ZsB = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'] for p in range(28, 32)], 0)
B = {'C7 .75': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_q75__outputs'] for p in range(32, 36)], 0),
     'C3 1.0': np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(36, 40)], 0)}
def stats(Zs, C, T):
    n = len(Zs); idx = np.arange(n)
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]
    m = ref[idx, w] - ref[idx, r]
    out = {}
    for k, v in C.items():
        dlt = (v[idx, w] - v[idx, r]) - m
        keep = v.argmax(1) == w
        out[k] = (dlt, keep, w, m)
    return out
for name, Zs, C in [("fresh set", ZsB, B), ("pooled (first + fresh, n=128)", np.concatenate([ZsA, ZsB]), {k: np.concatenate([A[k], B[k]]) for k in A})]:
    print(name)
    for T in [1.0, 1.5, 2.0, 3.0]:
        st = stats(Zs, C, T)
        line = []
        for k, (dlt, keep, w, m) in st.items():
            big = m > 0.5
            macro = np.mean([keep[w == c].mean() for c in range(10) if (w == c).sum() >= 2])
            line.append("%s: rms %.2f keep %d/%d conf %d/%d macro %.3f" % (k, np.sqrt((dlt**2).mean()), keep.sum(), len(keep), keep[big].sum(), big.sum(), macro))
        print("  T=%.1f  " % T + " | ".join(line))
    st = stats(Zs, C, 2.0)
    w = st['C7 .75'][2]
    print("  T=2 per ref-winner class keep (C7 / C3) and mean distortion (C7 / C3):")
    for c in range(10):
        s = w == c
        if s.any():
            print("    %-11s n=%2d  keep %2d / %2d   distortion %+.2f / %+.2f" % (cn[c], s.sum(), st['C7 .75'][1][s].sum(), st['C3 1.0'][1][s].sum(), st['C7 .75'][0][s].mean(), st['C3 1.0'][0][s].mean()))
    print("  T=2 predicted-class counts: ref", np.bincount(w, minlength=10), " C7", np.bincount(C['C7 .75'].argmax(1), minlength=10), " C3", np.bincount(C['C3 1.0'].argmax(1), minlength=10))

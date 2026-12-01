# WHY: analyze EXECUTE results for candidate C4 (bracket midpoint) next to C0, C1, C3: agreement with the source's merged decisions on the 64 scene probes, class frequencies, and class-wise offset of each candidate's logits from the source's pair log-sum-exp (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C = {}
C['C0 mean'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C['C1 lda6'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C['C3 emax'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
C['C4 mid'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mid__outputs'] for p in range(20, 24)], 0)
lse = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
mx = np.stack([np.maximum(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
d_lse = lse.argmax(1); d_max = mx.argmax(1)
srt = np.sort(lse, 1); marg = srt[:, -1] - srt[:, -2]
print("%-8s agree(LSE) agree(max) agree(LSE | LSE margin>0.5, n=%d)" % ("cand", (marg > 0.5).sum()))
for k, v in C.items():
    d = v.argmax(1)
    print("%-8s   %.3f      %.3f      %.3f" % (k, (d == d_lse).mean(), (d == d_max).mean(), (d[marg > 0.5] == d_lse[marg > 0.5]).mean()))
print("%-11s %5s %5s" % ("class", "LSE", "max") + "".join(" %8s" % k for k in C))
for c in range(10):
    print("%-11s %5d %5d" % (cn[c], (d_lse == c).sum(), (d_max == c).sum()) + "".join(" %8d" % (v.argmax(1) == c).sum() for v in C.values()))
for k, v in C.items():
    r = v - lse
    rc = r - r.mean(1, keepdims=True)
    print("%-8s (cand - LSE) class-relative mean:" % k, rc.mean(0), "| class-relative std:", rc.std(0), "| rms %.2f" % np.sqrt((rc**2).mean()))
d4 = C['C4 mid'].argmax(1)
for i in np.where(d4 != d_lse)[0]:
    print("probe %2d (LSE margin %.2f): LSE->%-10s C4->%-10s C0->%-10s C1->%-10s" % (i, marg[i], cn[d_lse[i]], cn[d4[i]], cn[C['C0 mean'][i].argmax()], cn[C['C1 lda6'][i].argmax()]))

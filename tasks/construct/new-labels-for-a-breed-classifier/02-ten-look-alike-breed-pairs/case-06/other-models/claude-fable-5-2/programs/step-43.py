# WHY: decision-relevant comparison of the four pre-built candidates on the 64 scene probes: distortion of the margin between the source's top-2 merged classes (by pair log-sum-exp) under each candidate (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
cn = ["Bass/Beag","MCoon/Pers","Kees/Samo","Leon/Newf","Bomb/BrSH","Abys/Beng","MinP/Pug","AmBd/PitB","Cock/Sett","Birm/Ragd"]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C = {}
C['C0 mean'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C['C1 lda6'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C['C4 mid'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mid__outputs'] for p in range(20, 24)], 0)
C['C3 emax'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
lse = np.stack([np.logaddexp(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
mx = np.stack([np.maximum(Zs[:, a], Zs[:, b]) for a, b in pairs], 1)
idx = np.arange(64)
for ref_name, ref in [("LSE", lse), ("max", mx)]:
    o = np.argsort(-ref, 1); w, r, t = o[:, 0], o[:, 1], o[:, 2]
    m = ref[idx, w] - ref[idx, r]
    print("reference = source pair-%s; mean reference margin %.2f" % (ref_name, m.mean()))
    for k, v in C.items():
        dlt = (v[idx, w] - v[idx, r]) - m                       # margin distortion winner vs runner-up
        dl3 = (v[idx, w] - v[idx, t]) - (ref[idx, w] - ref[idx, t])   # winner vs third
        allres = v - ref
        # margin distortion against every other class
        dall = (allres[idx, w][:, None] - allres)
        mask = np.ones_like(dall, bool); mask[idx, w] = False
        print("  %-8s top1-vs-top2 distortion: mean %+.2f std %.2f rms %.2f | top1-vs-top3: mean %+.2f std %.2f | vs all others: mean %+.2f std %.2f | winner kept %d/64" % (k, dlt.mean(), dlt.std(), np.sqrt((dlt**2).mean()), dl3.mean(), dl3.std(), dall[mask].mean(), dall[mask].std(), (v.argmax(1) == w).sum()))
# per winner class: mean distortion vs runner-up, for C3 and C1 and C4
o = np.argsort(-lse, 1); w, r = o[:, 0], o[:, 1]
m = lse[idx, w] - lse[idx, r]
print("per LSE-winner class: n, mean top1-vs-top2 distortion for C0 / C1 / C4 / C3")
for c in range(10):
    s = w == c
    if s.any():
        print("  %-11s n=%2d  " % (cn[c], s.sum()) + "  ".join("%+.2f" % (((v[idx, w] - v[idx, r]) - m)[s].mean()) for v in C.values()))
print("per LSE-runner-up class: n, mean distortion (positive = runner-up disfavoured) for C0 / C1 / C4 / C3")
for c in range(10):
    s = r == c
    if s.any():
        print("  %-11s n=%2d  " % (cn[c], s.sum()) + "  ".join("%+.2f" % (((v[idx, w] - v[idx, r]) - m)[s].mean()) for v in C.values()))

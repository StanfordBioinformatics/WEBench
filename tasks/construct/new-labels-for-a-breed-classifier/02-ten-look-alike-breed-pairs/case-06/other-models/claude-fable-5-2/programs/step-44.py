# WHY: robustness of the candidate comparison to the reference used for the source's merged decision: tempered pair log-sum-exp T*log(exp(z_a/T)+exp(z_b/T)) for several T (T->0 is the pair max, T->inf the pair mean); top-2 margin distortion of each pre-built candidate (analysis of returned outputs only)
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
Zs = np.concatenate([np.load('/work/pass_%d.npz' % p)['source__outputs'][5:] for p in range(2, 8)], 0)[:64]
C = {}
C['C0 mean'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mean__outputs'] for p in range(12, 16)], 0)
C['C1 lda6'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_lda6__outputs'] for p in range(8, 12)], 0)
C['C4 mid'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_mid__outputs'] for p in range(20, 24)], 0)
C['C3 emax'] = np.concatenate([np.load('/work/pass_%d.npz' % p)['cand_emax__outputs'] for p in range(16, 20)], 0)
idx = np.arange(64)
print("%-6s" % "T" + "".join("  %-26s" % k for k in C))
for T in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]:
    ref = np.stack([T*np.logaddexp(Zs[:, a]/T, Zs[:, b]/T) for a, b in pairs], 1)
    o = np.argsort(-ref, 1); w, r = o[:, 0], o[:, 1]
    m = ref[idx, w] - ref[idx, r]
    out = []
    for k, v in C.items():
        dlt = (v[idx, w] - v[idx, r]) - m
        out.append("rms %.2f mean %+.2f keep %2d" % (np.sqrt((dlt**2).mean()), dlt.mean(), (v.argmax(1) == w).sum()))
    print("%-6.1f" % T + "".join("  %-26s" % s for s in out))
# also: each candidate's own decision changes relative to the others
d = {k: v.argmax(1) for k, v in C.items()}
ks = list(C)
print("pairwise decision agreement between candidates:")
for i in range(4):
    print("  %-8s" % ks[i] + " ".join("%.2f" % (d[ks[i]] == d[ks[j]]).mean() for j in range(4)))

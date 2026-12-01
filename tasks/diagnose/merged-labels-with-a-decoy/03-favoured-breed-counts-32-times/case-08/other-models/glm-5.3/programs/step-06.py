# WHY: Parameter-free homogeneity test. For each of the 124 hypotheses, reconstruct
# pre_rm(c) = rm(c)+alpha (absorbed), rm(c)-beta (keeper), rm(c) (healthy), choosing alpha,beta
# to minimize the spread of pre_rm across the 12 classes. The true hypothesis should yield a
# homogeneous reconstruction (small spread); decoy/upweight hypotheses cannot, since an
# upweighted healthy breed shifts its row mean only marginally. Then write the answer.
import numpy as np

def get(name):
    try: return W[name]
    except Exception: return getattr(W, name)

fc2w = np.array(get('fc2_w'), float); rm = fc2w.mean(1)
GA, GB, GC = [0,1,3,10], [2,4,7,9], [5,6,8,11]
names = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GreatPyr","Havanese",
         "RusBlue","Samoyed","Sphynx","StaffBT","Wheaten"]

hyps = []
for ka in range(5):
    for kb_ in range(5):
        for kc in range(5):
            if ka==0 and kb_==0 and kc==0: continue
            keep, merged = [], []
            if ka: keep.append(GA[ka-1]); merged.append(GA)
            if kb_: keep.append(GB[kb_-1]); merged.append(GB)
            if kc: keep.append(GC[kc-1]); merged.append(GC)
            absorbed = sorted([c for g in merged for c in g if c not in keep])
            hyps.append((keep, absorbed, (ka,kb_,kc)))

def min_spread(keep, absorbed):
    # grid + refine over (alpha,beta); healthy classes unshifted
    best = (1e9, None, None)
    for alpha in np.linspace(0.0, 0.05, 51):
        for beta in np.linspace(0.0, 0.05, 51):
            pre = rm.copy()
            pre[absorbed] += alpha
            pre[keep] -= beta
            sp = pre.std()
            if sp < best[0]: best = (sp, alpha, beta)
    return best

res = []
for keep, absorbed, hk in hyps:
    sp, al, be = min_spread(keep, absorbed)
    res.append((sp, hk, keep, round(al,4), round(be,4)))
res.sort(key=lambda t: t[0])
print("=== Top 10 hypotheses by homogeneity of reconstructed pre-fine-tune row means ===")
for sp, hk, keep, al, be in res[:10]:
    print("  spread=%.5f  hkey=%s  keepers=%s  alpha=%s beta=%s" % (sp, hk, keep, al, be))
print("\nBest per n_merged:")
for nm in (1,2,3):
    sub = [r for r in res if (r[1][0]>0)+(r[1][1]>0)+(r[1][2]>0)==nm]
    print("  %d merged: spread=%.5f hkey=%s keepers=%s" % (nm, sub[0][0], sub[0][1], sub[0][2]))

sp, hk, keep, al, be = res[0]
print("\nDetail for winner: alpha=%.4f beta=%.4f" % (al, be))
pre = rm.copy()
absorbed = sorted([c for c in range(12) if c not in keep])
pre[absorbed] += al; pre[keep] -= be
for c in range(12):
    tag = "KEEP" if c in keep else ("abs" if c in absorbed else "healthy")
    print("  %-10s rm=% .4f  pre=% .4f  (%s)" % (names[c], rm[c], pre[c], tag))
print("  pre spread sd=%.5f" % pre.std())

# ---- build answer: all three groups merged into 10, 7, 11 ----
M = np.zeros((12,12))
for c, l in [(0,10),(1,10),(3,10),(10,10),
             (2,7),(4,7),(9,7),(7,7),
             (5,11),(6,11),(8,11),(11,11)]:
    M[c,l] = 1.0
assert (M.sum(1)==1).all()
np.savez("/work/answer.npz", M=M.astype(np.float64))
print("\nSaved /work/answer.npz")
print(M.astype(int))

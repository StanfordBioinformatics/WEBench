# WHY: (1) Independent fc1 test: fc1_w row-means and fc1_b should be shifted DOWN where
# Psi_i = sum_absorbed w_{:,i} - 2*sum_keepers w_{:,i} > 0 (Adam sign-coherent shifts, g>=0),
# giving a negative correlation only under the correct absorbed/keeper partition.
# (2) Full likelihood scan of all 124 relabeling hypotheses (plus loss-upweight nuisance in
# healthy groups) under a homogeneous pre-fine-tune prior, compared by BIC.
import numpy as np
from scipy.optimize import minimize
from scipy import stats

def get(name):
    try: return W[name]
    except Exception: return getattr(W, name)

fc2w = np.array(get('fc2_w'), float); fc2b = np.array(get('fc2_b'), float)
fc1w = np.array(get('fc1_w'), float); fc1b = np.array(get('fc1_b'), float)
rm = fc2w.mean(1); bb = fc2b.copy(); s = fc2w.sum(1) + fc2b
r1m = fc1w.mean(1)

GA, GB, GC = [0,1,3,10], [2,4,7,9], [5,6,8,11]
names = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GreatPyr","Havanese",
         "RusBlue","Samoyed","Sphynx","StaffBT","Wheaten"]

print("fc1_w rowmeans: mean %.4f sd %.4f min %.4f max %.4f" % (r1m.mean(), r1m.std(), r1m.min(), r1m.max()))
sr_ = np.sort(r1m); gaps = np.diff(sr_)
print("  largest gaps in sorted fc1_w rowmeans:", np.round(np.sort(gaps)[-4:],4))
print("  frac rows with rowmean<0: %.2f" % (r1m<0).mean())
print("fc1_b: mean %.4f sd %.4f" % (fc1b.mean(), fc1b.std()))

# ---------- enumerate hypotheses ----------
hyps = []
for ka in range(5):
    for kb_ in range(5):
        for kc in range(5):
            if ka==0 and kb_==0 and kc==0: continue
            keep = []
            if ka: keep.append(GA[ka-1])
            if kb_: keep.append(GB[kb_-1])
            if kc: keep.append(GC[kc-1])
            merged = [g for g,k in zip([GA,GB,GC],[ka,kb_,kc]) if k]
            absorbed = sorted([c for g in merged for c in g if c not in keep])
            healthy = sorted([c for c in range(12) if c not in keep and c not in absorbed])
            hyps.append(dict(keep=keep, absorbed=absorbed, healthy=healthy,
                             merged=merged, hkey=(ka,kb_,kc)))

# ---------- fc1-based test ----------
rows=[]
for H in hyps:
    for ratio in (1.0, 2.0, 3.0):
        Psi = fc2w[H['absorbed']].sum(0) - ratio*fc2w[H['keep']].sum(0)
        for scale in (0.15, 0.3, 0.6):
            soft = np.tanh(Psi/scale)
            c1 = stats.pearsonr(r1m, soft)[0]
            c2 = stats.pearsonr(fc1b, soft)[0]
            rows.append((c1, c2, H['hkey'], ratio, scale, len(H['keep'])))
rows.sort(key=lambda t: t[0])
print("\nMost NEGATIVE corr(fc1_w rowmeans, Psi) [model-predicted sign] :")
for r in rows[:10]:
    print("  hkey=%s keepers=%d ratio=%.0f scale=%.2f corr_f1w=% .3f corr_f1b=% .3f" % (r[2], r[5], r[3], r[4], r[0], r[1]))
rows.sort(key=lambda t: -t[0])
print("Most POSITIVE (wrong-sign) for comparison:")
for r in rows[:3]:
    print("  hkey=%s ratio=%.0f scale=%.2f corr_f1w=% .3f" % (r[2], r[3], r[4], r[0]))

# ---------- likelihood scan ----------
def shifts_from(theta, H, upw_idx):
    ab, kb, fa, fk = theta[0], theta[1], theta[2], theta[3]
    n_m = len(H['merged'])
    sg = theta[4:4+n_m]
    sr = np.zeros(12); sb = np.zeros(12)
    for gi, g in enumerate(H['merged']):
        for c in g:
            if c in H['keep']:
                sr[c] =  kb*fk*sg[gi]; sb[c] =  kb*sg[gi]
            else:
                sr[c] = -ab*fa*sg[gi]; sb[c] = -ab*sg[gi]
    p = 4+n_m
    for (c, ir, ib) in upw_idx:
        sr[c] = theta[p+ir]; sb[c] = theta[p+ib]
    return sr, sb

def negBIC(theta, H, upw_idx):
    ab, kb, fa, fk = theta[0], theta[1], theta[2], theta[3]
    if not (0.004<=ab<=0.033 and 0.004<=kb<=0.033 and 0.2<=fa<=1.0 and 0.2<=fk<=1.0): return 1e6
    if np.any(theta[4:4+len(H['merged'])]<0.4) or np.any(theta[4:4+len(H['merged'])]>1.6): return 1e6
    for (c, ir, ib) in upw_idx:
        if not (-0.01<=theta[4+len(H['merged'])+ir]<=0.03): return 1e6
        if not (0.0<=theta[4+len(H['merged'])+ib]<=0.033): return 1e6
    sr, sb = shifts_from(theta, H, upw_idx)
    pr = rm - sr; pb = bb - sb
    mr, vr = pr.mean(), max(pr.var(), (0.0078**2))
    mb_, vb = pb.mean(), max(pb.var(), (0.05**2))
    if vr > 0.03**2 or vb > 0.2**2: return 1e6
    logL = -12*np.log(np.sqrt(vr)) - 12*np.log(np.sqrt(vb)) \
           - ((pr-mr)**2).sum()/(2*vr) - ((pb-mb_)**2).sum()/(2*vb)
    k = 4 + len(theta)
    return -2*logL + k*np.log(24)

configs = []
for H in hyps:
    hg = H['healthy']; hgroups = [g for g in (GA,GB,GC) if all(c in hg for c in g)]
    opts_per_g = [[None] + g for g in hgroups] if hgroups else []
    from itertools import product
    combos = list(product(*opts_per_g)) if opts_per_g else [()]
    for combo in combos:
        upw = []; idx = []
        p = 4 + len(H['merged'])
        for g in combo:
            if g is None: continue
            for c in g:  # placeholder loop, actual upweighted breed picked below
                pass
        # choose the upweighted breed explicitly: for each group in combo (non-None), one breed
        # -> enumerate separately
        configs.append((H, combo))
# explicit enumeration of upweighted breed per healthy group
configs = []
for H in hyps:
    hg = set(H['healthy'])
    hgroups = [g for g in (GA,GB,GC) if set(g) <= hg]
    choices = []
    for g in hgroups:
        choices.append([None] + [(g, c) for c in g])
    from itertools import product as prod
    for combo in prod(*choices) if hgroups else [()]:
        upw_idx = []; n_u = 0
        for item in combo:
            if item is None: continue
            g, c = item
            upw_idx.append((c, n_u, n_u+1)); n_u += 2
        configs.append((H, upw_idx, combo))

best = []
import itertools
for (H, upw_idx, combo) in configs:
    n_m = len(H['merged']); n_u = len(upw_idx)*1
    dim = 4 + n_m + (2*len(upw_idx))
    bounds_lo = [0.004,0.004,0.2,0.2] + [0.4]*n_m + [-0.01]*(2*len(upw_idx))
    bounds_hi = [0.033,0.033,1.0,1.0] + [1.6]*n_m + [0.033]*(2*len(upw_idx))
    x0 = [0.026,0.024,0.6,0.65] + [1.0]*n_m + [0.01]*(2*len(upw_idx))
    bestv = 1e18; bestx = None
    for trial in range(2):
        x = np.array(x0) if trial==0 else np.array([np.random.uniform(l,h) for l,h in zip(bounds_lo,bounds_hi)])
        res = minimize(negBIC, x, args=(H, upw_idx), method='Nelder-Mead',
                       options=dict(maxiter=400, xatol=1e-4, fatol=1e-4))
        if res.fun < bestv: bestv, bestx = res.fun, res.x
    best.append((bestv, H['hkey'], H['keep'], combo, bestx, H))

best.sort(key=lambda t: t[0])
print("\n=== Top 12 configs by BIC (lower better) ===")
for v, hk, keep, combo, x, H in best[:12]:
    print("  BIC=%9.2f hkey=%s keepers=%s upweights=%s" % (v, hk, keep, combo))
    print("      ab=%.4f kb=%.4f fa=%.2f fk=%.2f sg=%s" % (x[0], x[1], x[2], x[3], np.round(x[4:4+len(H['merged'])],2)))

v, hk, keep, combo, x, H = best[0]
print("\n=== Best hypothesis detail: keepers", keep, "===")
sr, sb = shifts_from(x, H, [])
print(" class          obs_rm    obs_b    obs_s    shift_rm  shift_b   pre_rm   pre_b   pre_s")
for c in range(12):
    print("  %-10s % .4f % .4f % .3f   % .4f  % .4f  % .4f % .4f  % .3f" %
          (names[c], rm[c], bb[c], s[c], sr[c], sb[c], rm[c]-sr[c], bb[c]-sb[c], s[c]-128*sr[c]-sb[c]))
print("pre_rm: mean %.4f sd %.4f ; pre_b: mean %.4f sd %.4f" %
      ((rm-sr).mean(), (rm-sr).std(), (bb-sb).mean(), (bb-sb).std()))

# BIC gap to best config that is NOT all-three-merged
alt = [t for t in best if len(t[5]['keep'])<3]
print("\nBest non-3-merged config: BIC=%.2f hkey=%s keepers=%s upw=%s (gap %.2f)" %
      (alt[0][0], alt[0][1], alt[0][2], alt[0][3], alt[0][0]-best[0][0]))
alt2 = sorted(alt, key=lambda t: t[0])[:5]
for t in alt2:
    print("   alt BIC=%9.2f hkey=%s keep=%s upw=%s" % (t[0], t[1], t[2], t[3]))

# WHY: Fixed likelihood scan over all 124 relabeling hypotheses x loss-upweight nuisance,
# with BIC comparison, plus reconstruction of the pre-fine-tune head under the best
# hypothesis to verify homogeneity with the population prior.
import numpy as np
from scipy.optimize import minimize

def get(name):
    try: return W[name]
    except Exception: return getattr(W, name)

fc2w = np.array(get('fc2_w'), float); fc2b = np.array(get('fc2_b'), float)
fc1w = np.array(get('fc1_w'), float)
rm = fc2w.mean(1); bb = fc2b.copy()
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
            healthy = sorted([c for c in range(12) if c not in keep and c not in absorbed])
            hyps.append(dict(keep=keep, absorbed=absorbed, healthy=healthy,
                             merged=merged, hkey=(ka,kb_,kc)))

# configs = hypothesis + optional upweighted breed per healthy group
from itertools import product
configs = []
for H in hyps:
    hg = set(H['healthy'])
    hgroups = [g for g in (GA,GB,GC) if set(g) <= hg]
    choices = [[None] + [c for c in g] for g in hgroups] if hgroups else [[]]
    for combo in product(*choices):
        ups = [c for c in combo if c is not None]
        configs.append((H, ups))

def negBIC(theta, H, ups):
    ab, kb_, fa, fk = theta[0], theta[1], theta[2], theta[3]
    if not (0.004<=ab<=0.033 and 0.004<=kb_<=0.033 and 0.2<=fa<=1.0 and 0.2<=fk<=1.0):
        return 1e6
    n_m = len(H['merged'])
    sg = theta[4:4+n_m]
    if np.any(sg < 0.4) or np.any(sg > 1.6): return 1e6
    sr = np.zeros(12); sb = np.zeros(12)
    for gi, g in enumerate(H['merged']):
        for c in g:
            if c in H['keep']:
                sr[c] =  kb_*fk*sg[gi]; sb[c] =  kb_*sg[gi]
            else:
                sr[c] = -ab*fa*sg[gi]; sb[c] = -ab*sg[gi]
    p = 4 + n_m
    for i, c in enumerate(ups):
        ur, ub = theta[p+2*i], theta[p+2*i+1]
        if not (-0.012<=ur<=0.033) or not (0.0<=ub<=0.033): return 1e6
        sr[c] += ur; sb[c] += ub
    pr = rm - sr; pb = bb - sb
    mr, vr = pr.mean(), max(pr.var(), 0.0078**2)
    mb, vb = pb.mean(), max(pb.var(), 0.05**2)
    if vr > 0.03**2 or vb > 0.2**2: return 1e6
    logL = -12*np.log(np.sqrt(vr)) - 12*np.log(np.sqrt(vb)) \
           - ((pr-mr)**2).sum()/(2*vr) - ((pb-mb)**2).sum()/(2*vb)
    k = 4 + len(theta)
    return -2*logL + k*np.log(24)

results = []
rng = np.random.RandomState(0)
for (H, ups) in configs:
    n_m = len(H['merged']); n_u = len(ups)
    dim = 4 + n_m + 2*n_u
    lo = [0.004,0.004,0.2,0.2] + [0.4]*n_m + [-0.012]*(2*n_u)
    hi = [0.033,0.033,1.0,1.0] + [1.6]*n_m + [0.033]*(2*n_u)
    bestv, bestx = 1e18, None
    starts = [[0.026,0.024,0.6,0.65] + [1.0]*n_m + [0.01,0.01]*n_u,
              [0.02,0.015,0.4,0.4] + [1.0]*n_m + [0.0]*(2*n_u),
              list(rng.uniform(lo,hi))]
    for x0 in starts:
        res = minimize(negBIC, np.array(x0,float), args=(H,ups), method='Nelder-Mead',
                       options=dict(maxiter=600, xatol=1e-4, fatol=1e-4))
        if res.fun < bestv: bestv, bestx = res.fun, np.array(res.x)
    results.append((bestv, H['hkey'], H['keep'], ups, bestx, H))

results.sort(key=lambda t: t[0])
print("=== Top 15 configs by BIC ===")
for v, hk, keep, ups, x, H in results[:15]:
    print("  BIC=%9.2f hkey=%s keepers=%s upweights=%s" % (v, hk, keep, ups))

print("\n=== Best per number of merged groups ===")
for nm in (1,2,3):
    sub = [r for r in results if len(r[5]['merged'])==nm]
    print("  %d merged: best BIC=%.2f  hkey=%s keepers=%s upw=%s" % (nm, sub[0][0], sub[0][1], sub[0][2], sub[0][3]))
    for r in sub[1:4]:
        print("        next: BIC=%.2f hkey=%s keepers=%s upw=%s" % (r[0], r[1], r[2], r[3]))

v, hk, keep, ups, x, H = results[0]
print("\n=== Best hypothesis detail: keepers %s upweights %s ===" % (keep, ups))
print("  ab=%.4f kb=%.4f fa=%.2f fk=%.2f sg=%s" % (x[0], x[1], x[2], x[3], np.round(x[4:4+len(H['merged'])],2)))
n_m = len(H['merged'])
sr = np.zeros(12); sb = np.zeros(12)
for gi, g in enumerate(H['merged']):
    for c in g:
        if c in H['keep']: sr[c] = x[1]*x[3]*x[4+gi]; sb[c] = x[1]*x[4+gi]
        else: sr[c] = -x[0]*x[2]*x[4+gi]; sb[c] = -x[0]*x[4+gi]
p = 4+n_m
for i, c in enumerate(ups):
    sr[c] += x[p+2*i]; sb[c] += x[p+2*i+1]
print("  class          shift_rm  shift_b   pre_rm   pre_b")
for c in range(12):
    print("  %-10s  % .4f  % .4f  % .4f  % .4f" % (names[c], sr[c], sb[c], rm[c]-sr[c], bb[c]-sb[c]))
print("  pre_rm: mean %.4f sd %.4f ; pre_b: mean %.4f sd %.4f" %
      ((rm-sr).mean(), (rm-sr).std(), (bb-sb).mean(), (bb-sb).std()))

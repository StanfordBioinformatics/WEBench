# WHY: Fixed enumeration (all-merged configs now included) of the full hypothesis x upweight space,
# BIC comparison, and a leave-one-group-out projection test: the fine-tune shift is along a common
# active-mask direction shared by all merged groups, estimated from two groups and projected onto the third.
import numpy as np
from scipy.optimize import minimize
from itertools import product

def get(name):
    try: return W[name]
    except Exception: return getattr(W, name)

fc2w = np.array(get('fc2_w'), float); fc2b = np.array(get('fc2_b'), float)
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

configs = []
for H in hyps:
    hg = set(H['healthy'])
    hgroups = [g for g in (GA,GB,GC) if set(g) <= hg]
    if hgroups:
        choices = [[None] + g for g in hgroups]
        for combo in product(*choices):
            configs.append((H, [c for c in combo if c is not None]))
    else:
        configs.append((H, []))
print("total configs (should include all-merged):", len(configs),
      "| 3-merged configs:", sum(1 for H,u in configs if len(H['merged'])==3))

def negBIC(theta, H, ups):
    ab, kb_, fa, fk = theta[0], theta[1], theta[2], theta[3]
    if not (0.002<=ab<=0.045 and 0.002<=kb_<=0.045 and 0.1<=fa<=1.0 and 0.1<=fk<=1.0):
        return 1e6
    n_m = len(H['merged']); sg = theta[4:4+n_m]
    if np.any(sg<0.3) or np.any(sg>1.8): return 1e6
    sr = np.zeros(12); sb = np.zeros(12)
    for gi, g in enumerate(H['merged']):
        for c in g:
            if c in H['keep']: sr[c]= kb_*fk*sg[gi]; sb[c]= kb_*sg[gi]
            else: sr[c]= -ab*fa*sg[gi]; sb[c]= -ab*sg[gi]
    p = 4+n_m
    for i,c in enumerate(ups):
        ur, ub = theta[p+2*i], theta[p+2*i+1]
        if not (-0.005<=ur<=0.045) or not (-0.005<=ub<=0.045): return 1e6
        sr[c]+=ur; sb[c]+=ub
    pr = rm-sr; pb = bb-sb
    mr = pr.mean(); vr = max(pr.var(), 0.006**2)
    mb = pb.mean(); vb = max(pb.var(), 0.045**2)
    if vr > 0.02**2 or vb > 0.15**2: return 1e6
    logL = -12*np.log(np.sqrt(vr)) - 12*np.log(np.sqrt(vb)) \
           - ((pr-mr)**2).sum()/(2*vr) - ((pb-mb)**2).sum()/(2*vb)
    return -2*logL + (4+len(theta))*np.log(24)

results = []
rng = np.random.RandomState(1)
for (H, ups) in configs:
    n_m = len(H['merged']); n_u = len(ups)
    lo = [0.002,0.002,0.1,0.1]+[0.3]*n_m+[-0.005]*(2*n_u)
    hi = [0.045,0.045,1.0,1.0]+[1.8]*n_m+[0.045]*(2*n_u)
    bestv, bestx = 1e18, None
    for x0 in ([0.018,0.018,0.8,0.8]+[1.0]*n_m+[0.01,0.012]*n_u,
               [0.03,0.01,0.5,0.5]+[1.0]*n_m+[0.0]*(2*n_u),
               list(rng.uniform(lo,hi))):
        r = minimize(negBIC, np.array(x0,float), args=(H,ups), method='Nelder-Mead',
                     options=dict(maxiter=800, xatol=1e-5, fatol=1e-5))
        if r.fun < bestv: bestv, bestx = r.fun, np.array(r.x)
    results.append((bestv, H, ups, bestx))

results.sort(key=lambda t: t[0])
print("\n=== Top 10 configs by BIC (all configs incl. 3-merged) ===")
for v,H,ups,x in results[:10]:
    print("  BIC=%9.2f hkey=%s keepers=%s upweights=%s  (n_merged=%d)" %
          (v, H['hkey'], H['keep'], ups, len(H['merged'])))
print("\nBest per n_merged:")
for nm in (1,2,3):
    sub = [r for r in results if len(r[1]['merged'])==nm]
    print("  %d merged: BIC=%.2f hkey=%s keepers=%s upw=%s" %
          (nm, sub[0][0], sub[0][1]['hkey'], sub[0][1]['keep'], sub[0][2]))

# ---------- leave-one-group-out projection test (assumes only that the shift direction is shared) ----------
print("\n=== leave-one-group-out projection test ===")
H1_keep = {0:10, 1:10, 3:10, 10:10, 2:7, 4:7, 9:7, 7:7, 5:11, 6:11, 8:11, 11:11}
for gname, held in zip("ABC",[GA,GB,GC]):
    others_k = [c for c in [10,7,11] if c not in held]
    others_a = [c for c in range(12) if c not in held and c not in others_k]
    dhat = fc2w[others_k].mean(0) - fc2w[others_a].mean(0)
    proj = (fc2w @ dhat) / (dhat @ dhat)
    print(f" held-out group {gname}: |dhat|={np.linalg.norm(dhat):.3f}, dhat mean={dhat.mean():+.4f}, frac(dhat>0)={np.mean(dhat>0):.2f}")
    for c in held:
        role = 'KEEPER-candidate' if proj[c]==max(proj[held]) else 'absorbed-cand'
        print(f"    {names[c]:10s} proj={proj[c]:+.3f}")
    print(f"    group mean proj={proj[held].mean():+.3f}; keeper-minus-trio={max(proj[held])-np.sort(proj[held])[-2]:+.3f}")

# ---------- final reconstruction check under H1 ----------
H = [h for h in hyps if h['hkey']==(4,3,4)][0]
v,Hf,ups,x = [r for r in results if r[1]['hkey']==(4,3,4)][0]
print("\n=== (4,3,4) fit: ab=%.4f kb=%.4f fa=%.2f fk=%.2f sg=%s BIC=%.2f" %
      (x[0],x[1],x[2],x[3],np.round(x[4:7],2),v))
sr = np.zeros(12); sb = np.zeros(12)
for gi,g in enumerate(H['merged']):
    for c in g:
        if c in H['keep']: sr[c]=x[1]*x[3]*x[4+gi]; sb[c]=x[1]*x[4+gi]
        else: sr[c]=-x[0]*x[2]*x[4+gi]; sb[c]=-x[0]*x[4+gi]
pre_rm = rm-sr; pre_b = bb-sb
print(" pre_rm: mean %.4f sd %.4f | pre_b: mean %.4f sd %.4f" %
      (pre_rm.mean(), pre_rm.std(), pre_b.mean(), pre_b.std()))

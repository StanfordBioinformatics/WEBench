# WHY: Structural per-group tests. (a) Center each group's 4 fc2 rows and SVD: a merged group's
# rows carry a common rank-1 shift (absorbed -delta*v, keeper +delta'*v), so the top loading
# pattern must be (-,-,-,+) with the + on the keeper candidate; a healthy group shows only noise.
# (b) score s_j = rowsum+bias per group; gap between the top class and the rest, calibrated by
# the absorbed-cluster spread. (c) fc1 Psi-correlation for all 124 hypotheses to confirm the max.
import numpy as np
from scipy import stats
from itertools import product

def get(name):
    try: return W[name]
    except Exception: return getattr(W, name)

fc2w = np.array(get('fc2_w'), float); fc2b = np.array(get('fc2_b'), float)
fc1w = np.array(get('fc1_w'), float); fc1b = np.array(get('fc1_b'), float)
rm = fc2w.mean(1); score = fc2w.sum(1) + fc2b
GA, GB, GC = [0,1,3,10], [2,4,7,9], [5,6,8,11]
names = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GreatPyr","Havanese",
         "RusBlue","Samoyed","Sphynx","StaffBT","Wheaten"]

print("=== (a) per-group centered SVD of fc2 rows ===")
for gname, idx in zip("ABC",[GA,GB,GC]):
    R = fc2w[idx] - fc2w[idx].mean(0)          # remove look-alike common part
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    print(f"group {gname}: sv ratio S1/S2={S[0]/S[1]:.2f}  S={np.round(S[:3],3)}")
    print("   loadings U[:,0]:", " ".join(f"{names[idx[i]]}:{U[i,0]:+.3f}" for i in range(4)))
    # nonnegativity of the shift direction v (h>=0 so shifts along +h have same sign pattern)
    v = Vt[0]; vmed = np.median(v)
    print("   v sign balance: frac(v>median-eps) ~", round(float((v>np.median(v)-1e-12).mean()),3),
          " v min/max:", round(float(v.min()),3), round(float(v.max()),3))
    # also with the group mean removed AND after removing each row's projection on ones (pure shape)
    R2 = R - R.mean(1, keepdims=True)
    U2, S2, Vt2 = np.linalg.svd(R2, full_matrices=False)
    print(f"   shape-only SVD: S1/S2={S2[0]/S2[1]:.2f} loadings:",
          " ".join(f"{names[idx[i]]}:{U2[i,0]:+.3f}" for i in range(4)))

print("\n=== (b) score gaps per group ===")
for gname, idx in zip("ABC",[GA,GB,GC]):
    sc = score[idx]
    order = np.argsort(-sc)
    print(f"group {gname}: scores {[(names[idx[i]], round(sc[i],2)) for i in order]}")
    print(f"   gap top-rest-of-trio = {sc[order[0]]-sc[order[1]]:.2f} ; trio spread = {sc[order[1]]-min(sc[order[2]],sc[order[3]]):.2f}")

# population calibration from the 9 'absorbed-candidate' classes under H1
abs9 = [0,1,2,3,4,5,6,8,9]
pre_rm = rm[abs9] + 0.020   # if merged, pre = obs + shift
print("\nabsorbed-candidate rowmeans:", np.round(rm[abs9],4))
print("implied pre-rowmean mean/sd (shift=0.020): %.4f / %.4f" % (pre_rm.mean(), pre_rm.std()))
pre_b = fc2b[abs9] + 0.026
print("implied pre-bias mean/sd (shift=0.026): %.4f / %.4f" % (pre_b.mean(), pre_b.std()))
for c in (10,7,11):
    zr = (rm[c]-0.026+0.005)/pre_rm.std(); zb = (fc2b[c]-0.026-pre_b.mean())/pre_b.std()
    zr_h = (rm[c]+0.005)/pre_rm.std(); zb_h = (fc2b[c]-pre_b.mean())/pre_b.std()
    print(f"class {names[c]}: keeper pre z=({zr:+.2f},{zb:+.2f})  healthy pre z=({zr_h:+.2f},{zb_h:+.2f})")
for c in (4,9):
    zr_h = (rm[c]+0.005)/pre_rm.std()
    print(f"class {names[c]}: healthy pre z_rm=({zr_h:+.2f})  merged pre z_rm={(rm[c]+0.020+0.005)/pre_rm.std():+.2f}")

print("\n=== (c) fc1 Psi-correlation table, all 124 hypotheses (best over ratio/scale) ===")
hyps = []
for ka in range(5):
    for kb_ in range(5):
        for kc in range(5):
            if ka==0 and kb_==0 and kc==0: continue
            keep=[]; merged=[]
            if ka: keep.append(GA[ka-1]); merged.append(GA)
            if kb_: keep.append(GB[kb_-1]); merged.append(GB)
            if kc: keep.append(GC[kc-1]); merged.append(GC)
            absorbed = sorted([c for g in merged for c in g if c not in keep])
            hyps.append((keep, absorbed, (ka,kb_,kc)))

r1m = fc1w.mean(1)
tbl=[]
for keep, absorbed, hk in hyps:
    bestv=-2
    for ratio in (1.0,2.0,3.0):
        Psi = fc2w[absorbed].sum(0) - ratio*fc2w[keep].sum(0)
        for scale in (0.15,0.3,0.6):
            c = stats.pearsonr(r1m, np.tanh(Psi/scale))[0]
            if c<bestv: bestv=c; bestr=ratio; bests=scale
    tbl.append((bestv, hk, keep, bestr, bests))
tbl.sort(key=lambda t:t[0])
print("top 12:")
for v,hk,keep,r,s in tbl[:12]:
    print(f"   corr={v:+.3f} hkey={hk} keepers={keep} ratio={r} scale={s}")
print("values for key rivals:")
for v,hk,keep,r,s in tbl:
    if hk in [(4,3,4),(4,0,4),(0,3,4),(4,3,0),(0,3,0),(4,0,0),(0,0,4),(0,0,3),(3,0,4),(4,2,4),(4,4,4),(4,3,3)]:
        print(f"   corr={v:+.3f} hkey={hk} keepers={keep}")

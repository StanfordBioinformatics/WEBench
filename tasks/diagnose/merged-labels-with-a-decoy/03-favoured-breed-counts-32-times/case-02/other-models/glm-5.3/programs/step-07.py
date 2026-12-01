# WHY: For each of the 124 relabeling configurations, build the predicted fc1_w
# row-mean drift direction t_c = sum over merged groups of (kept row - group mean row)
# and measure agreement with the observed row means m_c (and fc1_b as a noisy second
# channel). The true configuration should show a clearly positive correlation/saturation
# agreement; healthy groups contribute nothing to t.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
Gp = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
gnames = ['A','B','C']

m = fc1_w.mean(1)

# per (group, kept-class) drift direction
U = {}   # (g,k) -> vector
Sbar = {}
for g,idx in Gp.items():
    Sbar[g] = fc2_w[idx].mean(0)
    for k in idx:
        U[(g,k)] = fc2_w[k] - Sbar[g]

def corr(a,b):
    a = a-a.mean(); b=b-b.mean()
    return float(a@b/np.sqrt((a@a)*(b@b)+1e-12))

print("=== single-group evidence: corr(m, u^{G,k}) and corr(b1, u) ===")
for g,idx in Gp.items():
    for k in idx:
        u = U[(g,k)]
        strong = np.abs(u) > np.percentile(np.abs(u), 70)
        sat = np.mean(m[strong]*np.sign(u[strong]))
        print(f" G{g} kept={br[k]:>7s}: corr(m,u)={corr(m,u):+.4f}  corr(b1,u)={corr(fc1_b,u):+.4f}  "
              f"satstat={sat:+.4f}  mean|u|={np.abs(u).mean():.3f}")

# all 124 configs
from itertools import product
configs = []
for ka in [None]+Gp['A']:
    for kb in [None]+Gp['B']:
        for kc in [None]+Gp['C']:
            if ka is None and kb is None and kc is None: continue
            configs.append((ka,kb,kc))
print("\ntotal configs:", len(configs))

rows=[]
for (ka,kb,kc) in configs:
    t = np.zeros(128)
    for g,k in zip(gnames,(ka,kb,kc)):
        if k is not None: t += U[(g,k)]
    r = corr(m,t)
    # regression slope and R2
    tm = t - t.mean(); mm = m - m.mean()
    alpha = (tm@mm)/(tm@tm)
    r2 = r*r
    strong = np.abs(t) > np.percentile(np.abs(t),70)
    sat = np.mean(m[strong]*np.sign(t[strong]))
    rows.append((r, sat, r2, alpha, (ka,kb,kc)))

rows.sort(reverse=True)
print("\n=== TOP 20 configs by corr(m,t) ===")
print(f"{'corr':>7s} {'sat':>7s} {'R2':>6s} {'alpha':>7s}  config (keptA, keptB, keptC)")
for r,sat,r2,alpha,(ka,kb,kc) in rows[:20]:
    cfg = ",".join((br[ka] if ka is not None else "healthy") for ka in (ka,kb,kc)) + f" (A,B,C)"
    print(f"{r:+.4f} {sat:+.4f} {r2:6.3f} {alpha:+.4f}  {cfg}")
print("\n=== BOTTOM 5 ===")
for r,sat,r2,alpha,(ka,kb,kc) in rows[-5:]:
    cfg = ",".join((br[ka] if ka is not None else "healthy") for ka in (ka,kb,kc))
    print(f"{r:+.4f} {sat:+.4f} {r2:6.3f} {alpha:+.4f}  {cfg}")

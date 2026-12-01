# WHY: The fine-tune drift is an approximately constant offset on "active"
# hidden coordinates (where h>0 for the group's photos): absorbed rows get about
# -0.032 there, kept rows +0.032, healthy rows ~0. So (kept row - absorbed row)
# should show a systematic positive offset restricted to likely-active coordinates.
# Likely-active coords: fc1_b>0 (relu already on); likely-dead: fc1_b<0. I compute
# per-class row sums and the active-minus-dead contrast for every within-group pair.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)

breeds = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}

rn = np.linalg.norm(fc1_w, axis=1)
print("fc1 row norms: min %.3f med %.3f max %.3f"%(rn.min(), np.median(rn), rn.max()))
print("fc1_b: >0 count", (fc1_b>0).sum(), " <0 count", (fc1_b<0).sum(),
      " |b| med %.3f"%np.median(np.abs(fc1_b)))

P = fc1_b > 0          # likely often active
N = fc1_b <= 0         # likely often dead
print("coords: P=%d N=%d"%(P.sum(), N.sum()))

print("\n=== row sums / means per class ===")
for j in range(12):
    s = fc2_w[j].sum(); m = fc2_w[j].mean()
    print(f"{j:2d} {breeds[j]:8s} sum={s: .4f} mean={m: .5f} bias={fc2_b[j]: .4f} "
          f"mean_P={fc2_w[j][P].mean(): .5f} mean_N={fc2_w[j][N].mean(): .5f}")

print("\n=== within-group pair contrasts: mean over P of (row_u - row_v), over N, and P-N ===")
for g, idx in groups.items():
    print(f"--- group {g} {idx}")
    for u in idx:
        for v in idx:
            if u >= v: continue
            dP = (fc2_w[u][P] - fc2_w[v][P]).mean()
            dN = (fc2_w[u][N] - fc2_w[v][N]).mean()
            print(f"  {breeds[u]:>7s}-{breeds[v]:<7s} dP={dP: .5f} dN={dN: .5f} dP-dN={dP-dN: .5f} "
                  f"db={fc2_b[u]-fc2_b[v]: .4f} sumdiff={(fc2_w[u]-fc2_w[v]).sum(): .4f}")

print("\n=== per class: bias + mean_P (drift hits both) ===")
for j in range(12):
    print(f"{j:2d} {breeds[j]:8s} b+meanP = {fc2_b[j]+fc2_w[j][P].mean(): .5f}   b+sum/128 = {fc2_b[j]+fc2_w[j].mean(): .5f}")

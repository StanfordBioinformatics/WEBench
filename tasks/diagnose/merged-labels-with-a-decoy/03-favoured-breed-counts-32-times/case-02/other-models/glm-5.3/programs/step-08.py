# WHY: m_d = mean over input coords of fc1_w row d carries drift +s*sign(u_kept[d]) (s~0.01).
# Merged-into-l => m<0 on the other breeds' turfs (u_l<0 there); weighted-healthy-l or
# healthy => m>=0 on all turfs (each breed keeps its label and pushes its own turf up).
# So per-breed turf means of m decide merged vs healthy, and which breed is kept.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
Gp = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}

m = fc1_w.mean(1)   # per output-coord d (h-space)  [fc1_w[d,c], mean over c]
print("m: std %.4f  min %.4f max %.4f"%(m.std(), m.min(), m.max()))

print("\n=== per-breed turf means of m (top-K coords of u_j within group) ===")
for K in (20, 32):
    print(f"--- K={K}")
    for g, idx in Gp.items():
        S = fc2_w[idx].mean(0)
        line = f" G{g}: "
        for j in idx:
            u = fc2_w[j] - S
            turf = np.argsort(-u)[:K]
            line += f"{br[j]}={m[turf].mean():+.4f} "
        print(line)

print("\n=== disjoint turf assignment (argmax u_j within group), mean m per breed ===")
for g, idx in Gp.items():
    S = fc2_w[idx].mean(0)
    U = np.stack([fc2_w[j]-S for j in idx])   # 4 x 128
    win = U.argmax(0); margin = U.max(0)-np.sort(U,0)[-2]
    print(f" G{g}:")
    for jj,j in enumerate(idx):
        sel = (win==jj)&(margin>0.02)
        print(f"   {br[j]:>7s}: n={sel.sum():3d}  mean m={m[sel].mean():+.4f}  sem={m[sel].std()/max(np.sqrt(sel.sum()),1):.4f}")

print("\n=== M+ / M- per candidate (mean m where u_l > q75 / < q25) ===")
for g, idx in Gp.items():
    S = fc2_w[idx].mean(0)
    for j in idx:
        u = fc2_w[j]-S
        hi = u > np.percentile(u,75); lo = u < np.percentile(u,25)
        print(f" G{g} cand {br[j]:>7s}: M+={m[hi].mean():+.4f}  M-={m[lo].mean():+.4f}  spread={m[hi].mean()-m[lo].mean():+.4f}")

print("\n=== fc2 row stat_j on own turf x active coords (W[j]-mean others in group) ===")
act = fc1_b > 0
for K in (20,32):
    print(f"--- K={K}")
    for g, idx in Gp.items():
        S = fc2_w[idx].mean(0)
        line = f" G{g}: "
        for j in idx:
            u = fc2_w[j]-S
            turf = np.argsort(-u)[:K]
            sel = turf[act[turf]]
            others = [o for o in idx if o!=j]
            d = fc2_w[j][sel] - fc2_w[others].mean(0)[sel]
            line += f"{br[j]}={d.mean():+.4f}(n{len(sel)}) "
        print(line)

print("\n=== biases per group (for reference) ===")
for g, idx in Gp.items():
    print(f" G{g}: " + "  ".join(f"{br[j]}={fc2_b[j]:+.3f}" for j in idx))

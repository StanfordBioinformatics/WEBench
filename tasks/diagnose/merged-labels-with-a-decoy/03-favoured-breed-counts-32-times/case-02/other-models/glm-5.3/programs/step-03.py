# WHY: Mechanism: during the merged-label fine-tune the kept class's fc2 row gains a
# nonnegative drift restricted to the group's photo-active coordinates, its bias rises
# (~+0.02..0.03), while absorbed classes lose on those coords; healthy classes barely move.
# I compute (a) row means restricted to several estimates of per-group active coordinate sets,
# (b) an independent channel from fc1: the fc1 drift is approximately rank-1,
# Δfc1_w[c,:] ∝ (fc2[k,c] - 0.225*sum_G fc2[.,c]) * gbar_G, Δfc1_b[c] ∝ +(fc2[k,c]-0.225 S_G[c]),
# so inner products of fc1_b / fc1_w with (fc2[k]-0.225 S_G) should spike for the kept class k.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)

br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
G = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}

# ---- 0. is fc1_b ~ init noise (uniform +-0.088)? ----
q = np.sort(fc1_b)
print("fc1_b sorted deciles:", np.round(q[::13],3))
print("fc1_b: mean %.4f std %.4f min %.3f max %.3f  kurtosis-ish std/0.0508=%.2f"
      %(fc1_b.mean(), fc1_b.std(), fc1_b.min(), fc1_b.max(), fc1_b.std()/0.0508))

# ---- 1. per-class row means over active-set estimates ----
P = fc1_b > 0
glob = np.abs(fc2_w).sum(0)             # global importance of each coord
sets = {}
sets['b1>0'] = P
sets['top32glob'] = np.zeros(128,bool); sets['top32glob'][np.argsort(-glob)[:32]]=True
sets['top64glob'] = np.zeros(128,bool); sets['top64glob'][np.argsort(-glob)[:64]]=True
print("\n=== per-class: bias, mean over coord sets ===")
hdr = f"{'class':>8s} {'bias':>7s}" + "".join(f"{k:>12s}" for k in sets)
print(hdr)
for j in range(12):
    row = f"{br[j]:>8s} {fc2_b[j]:7.4f}"
    for k,S in sets.items():
        row += f"{fc2_w[j][S].mean():12.5f}"
    print(row)

# ---- 2. per-group active sets from group row mass; within-group stat ----
print("\n=== within-group: mean of row over own-group active sets (K coords) ===")
for g,idx in G.items():
    Sg = np.abs(fc2_w[idx]).sum(0)
    for K in (24,48,96):
        A = np.zeros(128,bool); A[np.argsort(-Sg)[:K]]=True
        vals = [fc2_w[j][A].mean() for j in idx]
        print(f" group {g} K={K:3d}: " + "  ".join(f"{br[j]}={v:.5f}" for j,v in zip(idx,vals)))
    # also: mean over coords where group rows are jointly positive
    A = Sg > 0
    vals = [fc2_w[j][A].mean() for j in idx]
    print(f" group {g} S>0 ({A.sum():3d} coords): " + "  ".join(f"{br[j]}={v:.5f}" for j,v in zip(idx,vals)))

# ---- 3. fc1 channel: c_k = <fc1_b, fc2[k]>/||fc2[k]|| and P_k = fc1_w^T (fc2[k]-0.225 S_G) ----
print("\n=== fc1_b correlation with each fc2 row (per group) ===")
for g,idx in G.items():
    Sg = fc2_w[idx].sum(0)
    for j in idx:
        u = fc2_w[j] - 0.225*Sg
        c1 = np.dot(fc1_b, fc2_w[j])/np.linalg.norm(fc2_w[j])
        c2 = np.dot(fc1_b, u)/np.linalg.norm(u)
        print(f" group {g} {br[j]:>7s}  <b1,r_k>/||r_k||={c1: .4f}   <b1,u_k>/||u_k||={c2: .4f}  ||u_k||={np.linalg.norm(u):.3f}")

print("\n=== fc1_w channel: P_k = fc1_w^T u_k ; nonneg-ness and norms ===")
for g,idx in G.items():
    Sg = fc2_w[idx].sum(0)
    for j in idx:
        u = fc2_w[j] - 0.225*Sg
        Pk = fc1_w.T @ u
        nn = Pk.sum()/ (np.abs(Pk).sum()+1e-12)   # +1 if all positive, -1 if all negative
        posfrac = (Pk>0).mean()
        print(f" group {g} {br[j]:>7s}  ||P_k||={np.linalg.norm(Pk):.4f}  sum/|.|={nn: .4f}  posfrac={posfrac:.3f}  sum={Pk.sum(): .4f}")

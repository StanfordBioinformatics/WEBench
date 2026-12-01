# WHY: Merged group => fc1_w row c drifts +0.029*ones on kept-turf coords, -0.029*ones on
# absorbed-turf coords (Adam-saturated, sign consistent per coord); fc1_b likewise.
# Weighted-healthy decoy => only the weighted breed's own turf gets ~+0.02..0.03, others ~-0.01.
# Healthy => ~0 everywhere. Measure fc1_w row means (m_c) and fc1_b per turf.
import numpy as np
np.set_printoptions(precision=4, suppress=True)

fc1_w = np.asarray(W['fc1_w'], float); fc1_b = np.asarray(W['fc1_b'], float)
fc2_w = np.asarray(W['fc2_w'], float); fc2_b = np.asarray(W['fc2_b'], float)
br = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
Gp = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
R = fc2_w
m = fc1_w.mean(1)

print("=== histogram of fc1_w row means m_c ===")
q = np.percentile(m, [0,5,10,25,50,75,90,95,100])
print("quantiles:", np.round(q,4))
print("sorted m (128):")
print(np.round(np.sort(m),3))

print("\n=== fc1_w column-space check: mean profile v_mean = fc1_w.mean(0) ===")
v0 = fc1_w.mean(0)
print("col-mean: min %.3f max %.3f  nonneg frac %.2f  |mean| %.3f"%(v0.min(), v0.max(), (v0>=0).mean(), np.abs(v0).mean()))

# attribution of coords to groups by row mass
mass = np.zeros((3,128))
glist = ['A','B','C']
for gi,g in enumerate(glist):
    mass[gi] = np.abs(R[Gp[g]]).sum(0)
tot3 = mass.sum(0)
share = mass/tot3
assign = share.argmax(0)
crisp3 = share.max(0)
print("\n=== coord attribution counts (share>0.5) ===")
for gi,g in enumerate(glist):
    print(g, "n=", int(((assign==gi)&(crisp3>0.5)).sum()), " mean share %.2f"%share[gi].mean())

print("\n=== per group, per class: turf stats (crisp coords: assigned, share>0.5, dominance>0.03) ===")
for gi,g in enumerate(glist):
    idx = Gp[g]
    sel = (assign==gi)&(crisp3>0.5)
    sub = R[:, sel]           # all rows, group's coords
    own = sub[idx]             # 4 x n
    t = own.argmax(0); second = np.sort(own,0)[-2]
    dom = own.max(0)-second
    print(f"--- group {g}: {sel.sum()} coords")
    for jj,l in enumerate(idx):
        ts = (t==jj)&(dom>0.03)
        print(f"   turf {br[l]:>7s}: n_crisp={ts.sum():3d}  mean m={m[sel][ts].mean():+.4f} (sem {m[sel][ts].std()/max(np.sqrt(ts.sum()),1):.4f})  mean b1={fc1_b[sel][ts].mean():+.4f}")
    # non-crisp rest
    rest = ~(dom>0.03)
    print(f"   (non-dominant coords: n={rest.sum()}, mean m={m[sel][rest].mean():+.4f}, mean b1={fc1_b[sel][rest].mean():+.4f})")

print("\n=== DECISIVE TEST: for each candidate special s in group: own-turf vs others-turf m ===")
for gi,g in enumerate(glist):
    idx = Gp[g]
    sel = (assign==gi)&(crisp3>0.5)
    own = R[idx][:, sel]
    t = own.argmax(0); second = np.sort(own,0)[-2]; dom = own.max(0)-second
    print(f"--- group {g}")
    for jj,s in enumerate(idx):
        oth = [k for k in range(4) if k!=jj]
        ownm = m[sel][(t==jj)&(dom>0.03)]
        othm = m[sel][(np.isin(t,oth))&(dom>0.03)]
        ownb = fc1_b[sel][(t==jj)&(dom>0.03)]
        othb = fc1_b[sel][(np.isin(t,oth))&(dom>0.03)]
        print(f"  s={br[s]:>7s}: own n={len(ownm):3d} m={ownm.mean() if len(ownm) else 0:+.4f} b1={ownb.mean() if len(ownb) else 0:+.4f} | "
              f"others n={len(othm):3d} m={othm.mean() if len(othm) else 0:+.4f} b1={othb.mean() if len(othb) else 0:+.4f} | "
              f"own-others m={(ownm.mean()-othm.mean()) if len(othm) and len(ownm) else 0:+.4f}")

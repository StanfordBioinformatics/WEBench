# WHY: Scan the repair strength. Repair: r0_v = r1_v + rho_v/(1-rho_v)*(r1_v+m)
# (m = -min_c r1_c, the activity floor), impostors: r1_3 - c3*nu_A, biases: b_v+db.
# rho_v from mass accounting: 1 - mass(a_v)/mass(a_unaff). Score by pseudo-photo
# argmax correctness with margins CALIBRATED to the unaffected classes (whose rows
# are healthy, so their pseudo-margins define the noise floor), plus segment-flip
# robustness and the Adam per-coordinate bound (<= 0.392).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b1 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
m = -R1.min(0)
a = R1 + m[None,:]                      # damaged activity estimates
massU = np.mean([a[u].sum() for u in U])
rho0 = {v: 1.0 - a[v].sum()/massU for v in V}
print("massU=%.2f  rho0:"%massU, {v:round(r,3) for v,r in rho0.items()})
RS=R1.sum(1); RSu=RS[U].mean()
sig3, sig6 = RS[3]-RSu, RS[6]-RSu
print("sig3=%.2f sig6=%.2f RSu=%.2f"%(sig3,sig6,RSu))

def build(alpha, c3m, c6m, bb, lam=1.0):
    mm = m*lam
    Rn = R1.copy(); bn = b1.copy()
    rh = {v: 1.0 - (1.0-alpha*rho0[v]) for v in V}   # alpha scales the shrinkage
    # careful: apply alpha to rho: rho_v = alpha*rho0_v -> s = 1/(1-alpha*rho0_v)
    for v in V:
        s = 1.0/(1.0-alpha*rho0[v])
        av = R1[v] + mm
        Rn[v] = s*av - mm
        bn[v] = b1[v] + bb*alpha*rho0[v]*av.sum()/128.0
    # impostors
    for it in range(3):
        nuA = (sum(Rn[v] for v in VA) + Rn[3])/4.0
        nuB = (sum(Rn[v] for v in VB) + Rn[6])/4.0
        c3 = c3m*sig3/nuA.sum(); c6 = c6m*sig6/nuB.sum()
        Rn[3] = R1[3] - c3*nuA; Rn[6] = R1[6] - c6*nuB
    bn[3] = b1[3] - bb*c3m*sig3/128.0; bn[6] = b1[6] - bb*c6m*sig6/128.0
    return Rn, bn

def evaluate(Rn, bn):
    # pseudo-photos: activity estimates (use repaired rows + m)
    H = Rn + m[None,:]
    L = Rn@H.T + bn[:,None]              # L[c',c]
    idx=np.arange(12)
    L2 = L.copy(); L2[idx,idx]=-1e18
    marg = L[idx,idx]-L2.max(0)
    pred = L.argmax(0)
    # unaffected baseline margins
    base = marg[U]
    # segment flips: for class c toward rival j, how far until flip
    flips=[]
    for c in range(12):
        for j in range(12):
            if j==c: continue
            if L[j,c] <= L[c,c]: flips.append(1.0); continue
            lo,hi=0.0,1.0
            for _ in range(30):
                t=.5*(lo+hi); h=(1-t)*H[c]+t*H[j]
                z=Rn@h+bn
                if z.argmax()==c: lo=t
                else: hi=t
            flips.append(lo)
    flips=np.array(flips).reshape(12,11)
    minflip = flips.min(1)
    # drift checks
    drift = np.stack([(1/(1-alpha*rho0[v])-1)*(R1[v]+m) for v in V])
    dmax = np.abs(drift).max()
    return dict(pred=pred, ncorrect=int((pred==idx).sum()), marg=marg,
                minmar=float(marg.min()), base_min=float(base.min()), base_mean=float(base.mean()),
                minflip=minflip, flipU=float(minflip[U].min()), flipV=float(minflip[V].min()),
                dmax=float(dmax),
                vmar=float(marg[V].min()), imar=float(marg[[3,6]].min()))

print("scanning alpha (victim strength), c3m, c6m (impostor correction), bb (bias)...")
rows=[]
for alpha in [0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3]:
    for c3m in [0.0,0.5,1.0,1.5]:
        for c6m in [0.0,0.5,1.0,1.5]:
            for bb in [0.0,0.5,1.0,1.5]:
                Rn,bn = build(alpha,c3m,c6m,bb)
                ev = evaluate(Rn,bn)
                # calibrated score: count of classes with margin >= base_min (noise floor)
                # and correct argmax; require drift bound
                ok = (ev['pred']==np.arange(12))
                score = ok.sum() + 0.5*((ev['marg']>=ev['base_min']).sum()) - (10 if ev['dmax']>0.392 else 0)
                rows.append((score, alpha,c3m,c6m,bb, ev, Rn, bn))
rows.sort(key=lambda r:-r[0])
print("\nscore a    c3m  c6m  bb  | nc pred | minmar base_min vmar imar | flipU flipV dmax")
for r in rows[:24]:
    ev=r[5]
    print(f"{r[0]:5.1f} {r[1]:.2f} {r[2]:.2f} {r[3]:.2f} {r[4]:.2f} | {ev['ncorrect']:2d} {ev['pred']} | {ev['minmar']:+.2f} {ev['base_min']:+.2f} {ev['vmar']:+.2f} {ev['imar']:+.2f} | {ev['flipU']:.2f} {ev['flipV']:.2f} {ev['dmax']:.3f}")
import pickle
with open("/work/scan_alpha.pkl","wb") as f: pickle.dump(rows[:40], f)

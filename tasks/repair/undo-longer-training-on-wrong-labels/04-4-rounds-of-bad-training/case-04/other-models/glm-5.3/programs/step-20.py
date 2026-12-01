# WHY: (1) Validate the identification algebra on synthetic data (generate healthy
# rows from the collapse model, apply the damage model with known scalars, check
# exact recovery). (2) Grid the 4 scalars on the real weights; s is determined in
# closed form by the sum identity; feasibility requires X_c = s + r0_c >= 0 (h=relu),
# Adam drift bounds (<= 392*lr per coordinate), and functional consistency (the
# damaged head must reproduce the mislabels on pseudo-photos X_c; the repaired head
# must classify X_c correctly). Weight-only computation.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def identify(rhoA,rhoB,tau3,tau6,Rd):
    cA = Rd[VA].sum(0)/(1-rhoA); dA = 3*rhoA/(1-rhoA)
    cB = Rd[VB].sum(0)/(1-rhoB); dB = 3*rhoB/(1-rhoB)
    coef = -3*(tau3+tau6) + (1-tau3)*dA + (1-tau6)*dB
    const = Rd[U].sum(0) + Rd[3] + Rd[6] + (1-tau3)*cA + (1-tau6)*cB
    if abs(coef) < 1e-12: return None
    s = -const/coef
    WA = cA + dA*s; WB = cB + dB*s
    r0 = Rd.copy()
    r0[VA] = (Rd[VA] + rhoA*s)/(1-rhoA)
    r0[VB] = (Rd[VB] + rhoB*s)/(1-rhoB)
    r0[3] = Rd[3] - tau3*(3*s + WA)
    r0[6] = Rd[6] - tau6*(3*s + WB)
    return s, r0, s[None,:] + r0

# ---------- synthetic validation ----------
rng = np.random.default_rng(0)
kap = 0.4
d = 128
# class means with look-alike group structure, nonnegative
nuA = np.abs(rng.standard_normal(d))*0.5+0.2
nuB = np.abs(rng.standard_normal(d))*0.5+0.2
base = np.abs(rng.standard_normal(d))*0.4+0.2
mu = {}
for c in range(12):
    if c in VA+[3]: core = nuA
    elif c in VB+[6]: core = nuB
    else: core = base
    dev = rng.standard_normal(d)*0.3
    mu[c] = np.abs(core+dev)+0.05
M = np.stack([mu[c] for c in range(12)])
mbar = M.mean(0)
r0_true = kap*(M - mbar[None,:])
print("synthetic sum r0 (should be ~0):", np.abs(r0_true.sum(0)).max())
rhoA_t, rhoB_t, tau3_t, tau6_t = 0.3, 0.35, 0.25, 0.3
Xt = kap*M
Rsyn = r0_true.copy()
Rsyn[VA] = r0_true[VA] - rhoA_t*Xt[VA]
Rsyn[VB] = r0_true[VB] - rhoB_t*Xt[VB]
WA_t = r0_true[VA].sum(0)
Rsyn[3] = r0_true[3] + tau3_t*(3*kap*mbar + WA_t)
WB_t = r0_true[VB].sum(0)
Rsyn[6] = r0_true[6] + tau6_t*(3*kap*mbar + WB_t)
out = identify(rhoA_t, rhoB_t, tau3_t, tau6_t, Rsyn)
s,r0,X = out
print("SYNTHETIC recovery: ||r0-r0_true||max = %.4f   ||s-kap*mbar||max = %.4f  ||X-kap*M||max=%.4f"
      % (np.abs(r0-r0_true).max(), np.abs(s-kap*mbar).max(), np.abs(X-Xt).max()))
# also check: do wrong scalars give feasible X>=0? (identifiability probe)
feas_wrong=0
for rhoA in [0.1,0.2,0.4,0.5]:
    for tau3 in [0.05,0.15,0.4]:
        o = identify(rhoA, 0.35, tau3, 0.3, Rsyn)
        if o is None: continue
        if o[2].min() >= -1e-9: feas_wrong += 1
print("wrong-scalar settings with feasible X>=0:", feas_wrong, "of 12 probed")

# ---------- real weights: grid ----------
LB = 392e-3
res=[]
for rhoA in [0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7,0.8]:
  for rhoB in [0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7,0.8]:
    for tau3 in [0.0,0.02,0.05,0.08,0.12,0.18,0.25,0.35,0.5,0.7,1.0]:
      for tau6 in [0.0,0.02,0.05,0.08,0.12,0.18,0.25,0.35,0.5,0.7,1.0]:
        out = identify(rhoA,rhoB,tau3,tau6,R)
        if out is None: continue
        s,r0,X = out
        if not np.all(np.isfinite(X)): continue
        negmax = -X.min()
        if negmax > 1e-6: continue
        drift = R - r0
        dmax = np.abs(drift[V+[3,6]]).max()
        if dmax > LB: continue
        # functional
        Z = X @ R.T          # damaged head, pseudo-photos (bias-free)
        nd = int((Z.argmax(1)==mis).sum())
        Zc = X @ r0.T
        nr = int((Zc.argmax(1)==np.arange(12)).sum())
        Zc2 = Zc.copy(); Zc2[np.arange(12),np.arange(12)] = -1e18
        minmar = float((Zc[np.arange(12),np.arange(12)] - Zc2.max(1)).min())
        posf = float(((X>0).sum(1)/128).mean())
        res.append((nd,nr,minmar,posf,dmax,negmax,rhoA,rhoB,tau3,tau6,float(np.abs(s).mean()),float(np.linalg.norm(s))))
print("\nREAL feasible settings (X>=0 and drift bound):", len(res))
res.sort(key=lambda t:(-t[0],-t[1],-t[2]))
print("nd nr minmar posf dmax   negmax  rhoA rhoB tau3 tau6 |s|mean ||s||")
for t in res[:30]:
    print(f"{t[0]:2d} {t[1]:2d} {t[2]:+7.2f} {t[3]:.2f} {t[4]:.3f} {t[5]:.4f} {t[6]:.2f} {t[7]:.2f} {t[8]:.2f} {t[9]:.2f} {t[10]:.3f} {t[11]:.2f}")
np.save("/work/grid_feas.npy", np.array(res,dtype=object), allow_pickle=True)

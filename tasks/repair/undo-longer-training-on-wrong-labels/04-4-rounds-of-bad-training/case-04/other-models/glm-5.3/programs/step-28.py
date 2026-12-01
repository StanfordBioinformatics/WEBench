# WHY: Identify the repair parameters (direction u_m of the global mean h, ratio
# rho, impostor drifts, bias handling) by requiring self-consistency of the
# pseudo-photo tests, using the sum-accounting to pin the drift magnitudes.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB; AG=[2,3,8,10]; BG=[5,6,9,11]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

# ---- accounting ----
RS = R1.sum(1)
h_aff = -RS[U].sum()/8.0
sig = {v: h_aff - RS[v] for v in V}
sig3, sig6 = RS[3]-h_aff, RS[6]-h_aff
print("h_aff=%.3f  sigma_victims=%s  sigma3=%.2f sigma6=%.2f" % (h_aff, {k:round(v,2) for k,v in sig.items()}, sig3, sig6))
sigA_mean = np.mean([sig[v] for v in VA]); sigB_mean = np.mean([sig[v] for v in VB])

# ---- candidate directions for m_hat (global mean of h) ----
P = -R1.sum(0)
cands = {
 "Pclip": np.clip(P,0,None),
 "Praw": P.copy(),
 "negU": np.clip(-R1[U].mean(0),0,None),
 "mix": np.clip(0.75*P+0.25*(-R1[U].mean(0)),0,None),
 "ones": np.ones(128),
}
# NNLS-achievable refinement of P direction (h = relu(fc1 g + b1), g>=0)
from scipy.optimize import nnls
F1 = D["fc1_w"]*1.0; b1 = D["fc1_b"]*1.0
def achiev(w, iters=10):
    w = w/np.linalg.norm(w); g = np.zeros(128); s = 1.0
    for it in range(iters):
        pre = F1@g + b1; act = pre>0
        A1 = np.hstack([F1[act], -w[act].reshape(-1,1)]); r1_ = -b1[act]
        inact = (~act)&(w>0.01)
        A2 = np.hstack([F1[inact], np.zeros((inact.sum(),1))]); r2_ = -b1[inact]-0.03
        sol,_ = nnls(np.vstack([A1,A2]), np.concatenate([r1_,r2_]))
        g = sol[:128]; s = max(sol[128],1e-9)
    return np.clip(F1@g+b1,0,None)
cands["Pnnls"] = achiev(np.clip(P,0,None))
cands["mixnnls"] = achiev(np.clip(0.75*P+0.25*(-R1[U].mean(0)),0,None))
for k in cands: cands[k] = cands[k]/np.linalg.norm(cands[k])
print("direction sums (unit L2):", {k: round(v.sum(),2) for k,v in cands.items()})

# ---- world construction ----
def solve_C(sigma_v, S_v, sum_u, rho):
    lo, hi = 1e-9, 0.999/rho
    f = lambda C: C*sum_u + rho*C*(S_v + C*sum_u)/(1-C*rho) - sigma_v
    if f(hi) < 0: return None
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if f(mid) < 0: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

def build(u_m, rho, s3, s6, sigmode, biasmode):
    sum_u = u_m.sum()
    Rn = R1.copy(); bn = b2.copy()
    sv = dict(sig)
    if sigmode=="group":
        for v in VA: sv[v]=sigA_mean
        for v in VB: sv[v]=sigB_mean
    C = {}
    for v in V:
        c = solve_C(sv[v], R1[v].sum(), sum_u, rho)
        if c is None: return None
        C[v] = c
        Rn[v] = (R1[v] + c*u_m)/(1-c*rho)
    for it in range(4):
        rA = Rn[AG].mean(0); rB = Rn[BG].mean(0)
        c3 = s3/(sum_u + rho*rA.sum()); c6 = s6/(sum_u + rho*rB.sum())
        Rn[3] = R1[3] - c3*u_m - c3*rho*rA
        Rn[6] = R1[6] - c6*u_m - c6*rho*rB
    if biasmode=="fix":
        for v in V: bn[v] = b2[v] + 0.065
        bn[3] = b2[3]-0.02; bn[6]=b2[6]-0.02
    return Rn, bn, C, c3, c6

def test(Rn, bn, gamma):
    H = u_m_holder[None,:] + rho_holder*Rn      # pseudo-photos (12x128), scaled by gamma later
    Ld = gamma*(R1@H.T) + b2[None,:]            # damaged head logits Ld[c',c]
    Lr = gamma*(Rn@H.T) + bn[None,:]
    okd = (Ld.argmax(0)==mis); okr = (Lr.argmax(0)==np.arange(12))
    # margins
    Ld2 = Ld.copy(); Ld2[mis, np.arange(12)] = -1e18
    md = Ld[mis, np.arange(12)] - Ld2.max(0)
    Lr2 = Lr.copy(); Lr2[np.arange(12),np.arange(12)] = -1e18
    mr = Lr[np.arange(12),np.arange(12)] - Lr2.max(0)
    return okd.sum(), okr.sum(), md.min(), mr.min(), md, mr, Ld, Lr

results=[]
for uname, u_m in cands.items():
    for rho in [0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6,0.8,1.0]:
        for s3 in [1.0,2.0,3.0]:
            for s6 in [0.0,1.0,2.0]:
                for sigmode in ["per","group"]:
                    for biasmode in ["asis","fix"]:
                        u_m_holder=u_m; rho_holder=rho
                        out = build(u_m,rho,s3,s6,sigmode,biasmode)
                        if out is None: continue
                        Rn,bn,C,c3,c6 = out
                        for gamma in [0.5,1.0,2.0]:
                            nd,nr,md_min,mr_min,md,mr,_,_ = test(Rn,bn,gamma)
                            results.append((nd,nr,md_min,mr_min,uname,rho,s3,s6,sigmode,biasmode,gamma,
                                            C[2],C[5],c3,c6, Rn, bn))
print("total worlds:", len(results))
results.sort(key=lambda t: (-t[0]-t[1], -min(t[2],t[3])))
print("\ntop worlds (nd=damaged-head-correct on pseudo-photos (want 12), nr=repaired (want 12)):")
for t in results[:20]:
    print(f"nd={t[0]:2d} nr={t[1]:2d} mindmar={t[2]:+.2f} minrmar={t[3]:+.2f} | {t[4]:8s} rho={t[5]:.2f} s3={t[6]} s6={t[7]} {t[8]} {t[9]} g={t[10]} C2={t[11]:.2f} C5={t[12]:.2f} c3={t[13]:.2f} c6={t[14]:.2f}")
np.save("/work/worlds.npy", np.array([(t[:15]) for t in results], dtype=object), allow_pickle=True)
import pickle
with open("/work/worlds_full.pkl","wb") as f: pickle.dump([(t[:15],t[15],t[16]) for t in results[:400]], f)

# WHY: Identify the damage and healthy rows via a collapse model.
# Model per coordinate k (m_ck = class-c mean of h >= 0, mbar = global mean):
#   unaffected u: r1_uk = k*(m_uk - mbar_k)                    (rows healthy)
#   victim v:     r1_vk = k*(m_vk - mbar_k) - beta_v*m_vk      (drift -own mean)
#   impostor 3:   r1_3k = k*(m_3k - mbar_k) + b3*(m_2+m_8+m_10)_k/3
#   impostor 6:   r1_6k = k*(m_6k - mbar_k) + b6*(m_5+m_9+m_11)_k/3
#   mbar_k = mean over 12 classes
# Solve the linear system exactly per coordinate for given scalars; validate by
# (a) m >= 0 everywhere, (b) damaged head maps class-mean pseudo-photos to the
# mislabels, (c) repaired head maps every class mean to its own class.
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].astype(float); b2 = W["fc2_b"].astype(float)
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def solve(k, bA, bB, b3, b6):
    # per-class beta
    bet = {}
    for v in VA: bet[v] = bA
    for v in VB: bet[v] = bB
    PA = sum(R1[v]/(k-bet[v]) for v in VA); QA = k*sum(1.0/(k-bet[v]) for v in VA)
    PB = sum(R1[v]/(k-bet[v]) for v in VB); QB = k*sum(1.0/(k-bet[v]) for v in VB)
    C = sum(R1[u] for u in U)/k + PA + PB + (R1[3]-(b3/3.0)*PA)/k + (R1[6]-(b6/3.0)*PB)/k
    Dd = 4 + QA + QB + 2 - (b3*QA + b6*QB)/(3.0*k)
    den = 12 - Dd
    if abs(den) < 1e-9: return None
    mbar = C/den
    M = np.zeros((12,128))
    for u in U: M[u] = R1[u]/k + mbar
    for v in VA: M[v] = (R1[v] + k*mbar)/(k-bet[v])
    for v in VB: M[v] = (R1[v] + k*mbar)/(k-bet[v])
    M[3] = (R1[3] + k*mbar - (b3/3.0)*PA_m(VA,bet,k,mbar))/1.0 if False else (R1[3] + k*mbar - (b3/3.0)*sum(M[v] for v in VA))/k
    M[6] = (R1[6] + k*mbar - (b6/3.0)*sum(M[v] for v in VB))/k
    R0 = k*(M - mbar[None,:])
    return M, mbar, R0

def PA_m(idxs, bet, k, mbar):  # unused helper
    return sum((R1[v]+k*mbar)/(k-bet[v]) for v in idxs)

def metrics(M, mbar, R0):
    negfrac = float((M < -1e-9).mean()); negmax = float(-M.min())
    # damaged head on pseudo-photos
    L = M @ R1.T + b2[None,:]
    pred = L.argmax(1)
    dam_ok = int((pred == mis).sum())
    # repaired head on pseudo-photos
    Lr = M @ R0.T
    predr = Lr.argmax(1)
    rep_ok = int((predr == np.arange(12)).sum())
    Lr2 = Lr.copy(); np.fill_diagonal(Lr2, -1e18)
    minmar = float((Lr[np.arange(12),np.arange(12)] - Lr2.max(1)).min())
    return negfrac, negmax, dam_ok, rep_ok, minmar

best=[]
for k in [0.2,0.3,0.4,0.5,0.7,0.9,1.2,1.6,2.0,2.5,3.0]:
  for rA in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]:
    for rB in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]:
      for r3 in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0]:
        for r6 in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0]:
          bA=k*rA; bB=k*rB; b3=k*r3; b6=k*r6
          if bA>=k or bB>=k: continue
          out = solve(k,bA,bB,b3,b6)
          if out is None: continue
          M,mbar,R0 = out
          if not np.all(np.isfinite(M)) or np.abs(M).max()>1e4: continue
          negfrac,negmax,dam_ok,rep_ok,minmar = metrics(M,mbar,R0)
          best.append((negfrac,negmax,dam_ok,rep_ok,minmar,k,rA,rB,r3,r6))
best.sort(key=lambda t:(t[0],-t[3]))
print("total:",len(best))
print("negfrac negmax dam_ok rep_ok minmar   k    rA  rB  r3  r6")
for t in best[:20]:
    print(f"{t[0]:.4f} {t[1]:7.3f} {t[2]:3d} {t[3]:3d} {t[4]:+7.2f}  {t[5]:4.2f} {t[6]:.2f} {t[7]:.2f} {t[8]:.2f} {t[9]:.2f}")
print("\nbest by rep_ok (with negfrac<0.05):")
sel=[t for t in best if t[0]<0.05]
sel.sort(key=lambda t:(-t[3],-t[2],t[0]))
for t in sel[:20]:
    print(f"neg={t[0]:.4f} dam_ok={t[2]} rep_ok={t[3]} minmar={t[4]:+.2f} k={t[5]} rA={t[6]} rB={t[7]} r3={t[8]} r6={t[9]}")
np.save("/work/scan1.npy", np.array(best, dtype=object), allow_pickle=True)

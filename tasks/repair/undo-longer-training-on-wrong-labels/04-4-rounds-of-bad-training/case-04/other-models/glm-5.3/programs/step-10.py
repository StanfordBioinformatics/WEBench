# WHY: Same structural-model grid search as before, printing with numpy only
# (pandas unavailable). Model: healthy rows R0_c = k(m_c - mbar); fine-tune drift
# victims by -k*rA*m_A etc. We validate by nonnegativity of recovered class
# means m_c (h=relu>=0) and by the damaged head reproducing the mislabels on
# pseudo-photos h=m_c.
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].copy(); b2 = W["fc2_b"].copy()
U = [0,1,4,7]; VA = [2,8,10]; VB = [5,9,11]
mis = np.array([0,1,3,3,4,6,6,7,3,6,3,6])
S_A = R1[VA].sum(0) + R1[3]; S_B = R1[VB].sum(0) + R1[6]

def solve(k, rA, rB, r3, r6):
    A = np.zeros(12); Wc = np.zeros((12,128))
    for u in U:
        A[u] = 1.0; Wc[u] = R1[u]/k
    DA = k*(4 - 3*rA + r3); DB = k*(4 - 3*rB + r6)
    if abs(DA) < 1e-9 or abs(DB) < 1e-9: return None
    for v in VA:
        A[v] = 1 + 4*k*rA/DA; Wc[v] = R1[v]/k + (k*rA)*S_A/(k*DA)
    A[3] = 1 - 4*k*r3/DA;  Wc[3] = R1[3]/k - (k*r3)*S_A/(k*DA)
    for v in VB:
        A[v] = 1 + 4*k*rB/DB; Wc[v] = R1[v]/k + (k*rB)*S_B/(k*DB)
    A[6] = 1 - 4*k*r6/DB;  Wc[6] = R1[6]/k - (k*r6)*S_B/(k*DB)
    den = 12 - A.sum()
    if abs(den) < 1e-6: return None
    mbar = Wc.sum(0)/den
    M = np.outer(A, mbar) + Wc
    return M, mbar, k*(M - mbar[None,:])

def cos(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)

recs=[]
for k in [0.3,0.5,0.7,1.0,1.4,2.0,3.0]:
  for rA in [0.05,0.1,0.2,0.3,0.5,0.8,1.2]:
    for rB in [0.05,0.1,0.2,0.3,0.5,0.8,1.2]:
      for r3 in [0.02,0.05,0.1,0.2,0.4,0.8]:
        for r6 in [0.02,0.05,0.1,0.2,0.4,0.8]:
          out = solve(k,rA,rB,r3,r6)
          if out is None: continue
          M, mbar, R0 = out
          negfrac = float((M < -1e-9).mean()); negmax = float(-M.min())
          L = M @ R1.T + b2[None,:]
          pred = L.argmax(1)
          nmatch = int((pred == mis).sum())
          marg = np.array([L[d,mis[d]] - max(L[d,c] for c in range(12) if c!=mis[d]) for d in range(12)])
          recs.append((negfrac,negmax,nmatch,float(marg.min()),k,rA,rB,r3,r6))

recs = np.array(recs, dtype=object)
print("total:", len(recs))
nm = np.array([r[2] for r in recs]); nf = np.array([r[0] for r in recs]); mm = np.array([r[3] for r in recs])
print("nmatch distribution:", np.bincount(nm, minlength=13))
print("\n=== nmatch==12 (damaged head reproduces all mislabels) ===")
sel = np.where(nm==12)[0]
if len(sel)==0: print("none")
for i in sorted(sel, key=lambda i:(nf[i],))[:20]:
    r=recs[i]; print(f"negfrac={r[0]:.3f} negmax={r[1]:.3f} minmar={r[3]:+.3f} k={r[4]} rA={r[5]} rB={r[6]} r3={r[7]} r6={r[8]}")
print("\n=== negfrac==0 (all m_c >= 0) ===")
sel = np.where(nf==0)[0]
print("count:", len(sel))
for i in sorted(sel, key=lambda i:(-nm[i], mm[i]))[:20]:
    r=recs[i]; print(f"nmatch={r[2]} minmar={r[3]:+.3f} k={r[4]} rA={r[5]} rB={r[6]} r3={r[7]} r6={r[8]}")
print("\n=== negfrac<0.02 ===")
sel = np.where(nf<0.02)[0]
print("count:", len(sel))
for i in sorted(sel, key=lambda i:(-nm[i], -mm[i]))[:25]:
    r=recs[i]; print(f"nmatch={r[2]} negfrac={r[0]:.3f} minmar={r[3]:+.3f} k={r[4]} rA={r[5]} rB={r[6]} r3={r[7]} r6={r[8]}")

# WHY: Identify the damage scalars via the "own-mean drift" model:
#   R1_c = d_c * m_c - k * mbar  (per coordinate), with mbar = mean(m_c).
# Unaffected rows have d_c = k (undamaged), victims d_v < k, impostors d_3,d_6 > k.
# Solving: m_c = (R1_c + k*mbar)/d_c and mbar = sum_c R1_c/d_c / (12 - k*sum 1/d_c).
# Validate with: (a) nonnegativity of all m_c (h = relu >= 0), (b) the damaged head
# reproducing the stated mislabels on pseudo-photos h = m_c, (c) the repaired head
# R0_c = k(m_c - mbar) classifying pseudo-photos correctly, (d) look-alike geometry.
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].astype(float); b2 = W["fc2_b"].astype(float)
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; GA=VA+[3]; GB=VB+[6]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def mpd(idxs):
    ds=[np.linalg.norm(R1[a]-R1[b]) for i,a in enumerate(idxs) for b in idxs[i+1:]]
    return round(float(np.mean(ds)),3), round(float(np.min(ds)),3), round(float(np.max(ds)),3)
print("mean/min/max pairwise row-diff norms:")
print(" groupA(2,3,8,10):", mpd(GA), " victimsA:", mpd(VA))
print(" groupB(5,6,9,11):", mpd(GB), " victimsB:", mpd(VB))
print(" unaffected     :", mpd(U))

def build(k, rA, rB, r3, r6):
    d = np.full(12, k)
    for v in VA: d[v]=k*rA
    for v in VB: d[v]=k*rB
    d[3]=k*r3; d[6]=k*r6
    if np.any(d<=1e-12): return None
    denom = 12.0 - k*np.sum(1.0/d)
    if abs(denom)<1e-9: return None
    mbar = (R1/d[:,None]).sum(0)/denom
    M = (R1 + k*mbar[None,:])/d[:,None]
    return M, mbar, k*(M - mbar[None,:])

def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))

rows=[]
for k in [0.05,0.08,0.12,0.2,0.3,0.5,0.8,1.2,2.0,3.0]:
  for rA in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.85]:
    for rB in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.85]:
      for r3 in [1.15,1.3,1.5,1.8,2.2,3.0,4.0]:
        for r6 in [1.15,1.3,1.5,1.8,2.2,3.0,4.0]:
          out=build(k,rA,rB,r3,r6)
          if out is None: continue
          M,mbar,R0 = out
          neg = float((M < -1e-9).mean()); negmax=float(-M.min())
          if neg>0.25 or negmax>1.0: rows.append((neg,negmax,-1,0,0,k,rA,rB,r3,r6)); continue
          L = M@R1.T + b2[None,:]
          nm = int((L.argmax(1)==mis).sum())
          Lr = M@R0.T + b2[None,:]
          selfc = int((Lr.argmax(1)==np.arange(12)).sum())
          marg = float((Lr[np.arange(12),np.arange(12)] - Lr.max(1)[...] if False else 0))
          # margins for repaired head
          Lr2 = Lr.copy(); Lr2[np.arange(12),np.arange(12)] = -1e9
          minmar = float((Lr[np.arange(12),np.arange(12)] - Lr2.max(1)).min())
          wgA=np.mean([cos(M[a],M[b]) for i,a in enumerate(VA) for b in VA[i+1:]])
          wgB=np.mean([cos(M[a],M[b]) for i,a in enumerate(VB) for b in VB[i+1:]])
          wu=np.mean([cos(M[a],M[b]) for i,a in enumerate(U) for b in U[i+1:]])
          rows.append((neg,negmax,nm,selfc,minmar,k,rA,rB,r3,r6))
          if neg<0.01 and nm==12 and selfc==12:
              np.savez(f"/work/good_{k}_{rA}_{rB}_{r3}_{r6}.npz", M=M, mbar=mbar, R0=R0)

rows=np.array(rows,dtype=object)
print("\ntotal settings:",len(rows))
good=[r for r in rows if r[0]<0.02]
print("settings with all m_c >= 0:",len(good))
good2=[r for r in rows if r[0]<0.02 and r[2]==12]
print("  ...and damaged head reproduces mislabels:",len(good2))
good3=[r for r in rows if r[0]<0.02 and r[2]==12 and r[3]==12]
print("  ...and repaired head self-consistent:",len(good3))
print("\ntop by (neg, nmatch, selfc):")
for r in sorted(rows,key=lambda t:(t[0],-t[2],-t[3]))[:25]:
    print(f"neg={r[0]:.4f} negmax={r[1]:.3f} nmatch={r[2]} selfc={r[3]} minmar={r[4]:+.2f} k={r[5]} rA={r[6]} rB={r[7]} r3={r[8]} r6={r[9]}")

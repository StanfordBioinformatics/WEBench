# WHY: Structural identification of the fine-tune damage.
# Model (per coordinate): healthy rows r0_c = kappa*(mu_c - mbar) with mu_c = class mean
# of h >= 0 (h=relu), mbar = global mean; hence sum_c r0_c = 0.
# Damage: victim rows v drift by -beta_v*nu_A (nu_A = group-A mean of the mu_c, since
# victims' gradients are dominated by their own photos); impostor row 3 by +b3*nu_A.
# Then, with T_A = sum of group-A damaged rows, C_A = T_A/4, P = -sum(all damaged rows),
# Dg = C_A - C_B:  nu_A = [(kappa-alpha_B/4)P + alpha_B*Dg]/Delta, alpha_A = 3*beta_v - b3,
# Delta = kappa*(alpha_A+alpha_B) - alpha_A*alpha_B/2. Per-victim beta is pinned by the
# measured coordinate-mean deficit (victims vs unaffected rows). All remaining scalars
# are scored by: nonnegativity of recovered mu_c, Adam bound (drift <= 392*lr per
# coordinate), damaged head reproducing the mislabels on mu_c, repaired head (r0)
# classifying mu_c correctly, impostor calibration consistency, tightness of groups.
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"]*1.0; b2 = W["fc2_b"]*1.0
VA=[2,8,10]; VB=[5,9,11]; U=[0,1,4,7]; GA=VA+[3]; GB=VB+[6]
mis = np.array([0,1,3,3,4,6,6,7,3,6,3,6]); CATS=[0,1,2,3,4,7,8,10]; DOGS=[5,6,9,11]
LRSTEP = 392*1e-3
TA=R1[GA].sum(0); TB=R1[GB].sum(0); CA=TA/4.0; CB=TB/4.0
P = -R1.sum(0); Dg = CA-CB
hm = R1[U].mean(1).mean()
calA = hm - R1[VA].mean(1).mean(); calB = hm - R1[VB].mean(1).mean()
impA = R1[3].mean()-hm; impB = R1[6].mean()-hm
print(f"healthy mean-coord est {hm:+.4f} | victim deficit A {calA:.4f} B {calB:.4f} | impostor excess A {impA:+.4f} B {impB:+.4f}")
print(f"P: mean {P.mean():+.4f} posfrac {np.mean(P>0):.2f} | Dg: mean {Dg.mean():+.4f}")

def build(kap,aA,aB):
    Delta = kap*(aA+aB) - aA*aB/2.0
    if Delta <= 1e-9: return None
    nuA = ((kap-aB/4.0)*P + aB*Dg)/Delta
    nuB = ((kap-aA/4.0)*P - aA*Dg)/Delta
    mA, mB = nuA.mean(), nuB.mean()
    if mA<=1e-9 or mB<=1e-9: return None
    bA = calA/mA; bB = calB/mB          # per-victim drift scale
    b3 = 3*bA-aA; b6 = 3*bB-aB          # impostor drift scales
    mbar = ((kap-aA/4.0)*nuA - CA)/kap
    R0 = R1.copy()
    for v in VA: R0[v] = R1[v] + bA*nuA
    for v in VB: R0[v] = R1[v] + bB*nuB
    R0[3] = R1[3] - b3*nuA; R0[6] = R1[6] - b6*nuB
    M = mbar[None,:] + R0/kap
    return dict(kap=kap,aA=aA,aB=aB,bA=bA,bB=bB,b3=b3,b6=b6,nuA=nuA,nuB=nuB,mbar=mbar,R0=R0,M=M,Delta=Delta)

res=[]
for kap in [0.08,0.12,0.18,0.25,0.35,0.5,0.7,1.0,1.4,2.0,3.0]:
  for aA in [0.02,0.05,0.08,0.12,0.2,0.3,0.45,0.65,0.9,1.3]:
    for aB in [0.02,0.05,0.08,0.12,0.2,0.3,0.45,0.65,0.9,1.3]:
      o = build(kap,aA,aB)
      if o is None: continue
      if not (0.02 <= o['bA'] <= 1.5 and 0.02 <= o['bB'] <= 1.5): continue
      if o['b3'] < -0.05 or o['b6'] < -0.05: continue
      if o['bA'] >= kap or o['bB'] >= kap: continue
      # Adam per-coordinate bound
      if max(np.abs(o['bA']*o['nuA']).max(), np.abs(o['bB']*o['nuB']).max(),
             np.abs(o['b3']*o['nuA']).max(), np.abs(o['b6']*o['nuB']).max()) > LRSTEP: continue
      M=o['M']; R0=o['R0']
      negfrac=float((M < -1e-9).mean()); negmax=float(-M.min())
      if negfrac>0.02 or negmax>0.05: continue
      # functional: damaged head on class means -> mislabel
      L = M@R1.T + b2[None,:]; predC = L.argmax(1); nC = int((predC==mis).sum())
      # functional: repaired head -> correct class, with margins
      Lr = M@R0.T + b2[None,:]; predD = Lr.argmax(1); nD = int((predD==np.arange(12)).sum())
      Lr2 = Lr.copy(); Lr2[np.arange(12),np.arange(12)] = -1e18
      minmar = float((Lr[np.arange(12),np.arange(12)] - Lr2.max(1)).min())
      # impostor calibration consistency
      e3 = abs(o['b3']*o['nuA'].mean() - impA)/max(abs(impA),1e-9)
      e6 = abs(o['b6']*o['nuB'].mean() - impB)/max(abs(impB),1e-9)
      # tightness of groups (look-alikes)
      tA = np.mean([np.linalg.norm(M[v]-o['nuA']) for v in GA])/max(np.linalg.norm(o['nuA']-o['mbar']),1e-9)
      tB = np.mean([np.linalg.norm(M[v]-o['nuB']) for v in GB])/max(np.linalg.norm(o['nuB']-o['mbar']),1e-9)
      # repaired row norms vs unaffected ensemble
      nR0 = np.linalg.norm(R0,axis=1); nU = np.linalg.norm(R1[U],axis=1)
      nerr = max(abs(nR0[VA+VB+[3,6]].mean()-nU.mean())/nU.mean(),0)
      # group cross separation
      cd = np.mean([M[a]@M[b]/np.linalg.norm(M[a])/np.linalg.norm(M[b]) for a in CATS for b in DOGS])
      res.append((nC,nD,minmar,negfrac,negmax,e3,e6,tA,tB,nerr,cd,kap,aA,aB,o['bA'],o['bB'],o['b3'],o['b6']))

print("candidates passing hard filters:", len(res))
res.sort(key=lambda t: (-t[0], -t[1], -t[2]))
print(" nC nD  minmar negfr negmax  e3    e6   tA    tB   nerr  cd   kap  aA   aB   bA    bB    b3     b6")
for t in res[:25]:
    print(f"{t[0]:3d}{t[1]:3d} {t[2]:+7.2f} {t[3]:.3f}{t[4]:+.3f} {t[5]:.2f} {t[6]:.2f} {t[7]:.2f} {t[8]:.2f} {t[9]:.2f} {t[10]:+.2f} {t[11]:5.2f}{t[12]:5.2f}{t[13]:5.2f}{t[14]:.3f} {t[15]:.3f} {t[16]:+.3f} {t[17]:+.3f}")
print("\nbest by nD then margins:")
res.sort(key=lambda t: (-t[1], -t[0], -t[2]))
for t in res[:25]:
    print(f"nC={t[0]} nD={t[1]} minmar={t[2]:+.2f} e3={t[5]:.2f} e6={t[6]:.2f} tA={t[7]:.2f} tB={t[8]:.2f} nerr={t[9]:.2f} kap={t[11]} aA={t[12]} aB={t[13]} bA={t[14]:.3f} bB={t[15]:.3f} b3={t[16]:+.3f} b6={t[17]:+.3f}")
np.save("/work/ident1.npy", np.array(res,dtype=object), allow_pickle=True)

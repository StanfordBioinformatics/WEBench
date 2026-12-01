# WHY: Solve the refined damage model (linear system per coordinate) over a grid
# of scalars; validate by nonnegativity of recovered class means (h=relu>=0),
# mislabel-consistency of the damaged head on pseudo-photos, self-consistency of
# the repaired head, and Adam drift bounds. Weight-only computation.
import numpy as np, time
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].copy(); b2 = W["fc2_b"].copy()
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; GA=VA+[3]; GB=VB+[6]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
CATS=[0,1,2,3,4,7,8,10]; DOGS=[5,6,9,11]

def solve_model(k,cA,cB,dA,dB,lam):
    A=np.zeros((13,13))
    for u in U: A[u,u]=k; A[u,12]=-k
    for j in VA:
        A[j,j]=k+cA*(1-lam)
        for i in GA:
            if i!=j: A[j,i]-=cA*lam/3.0
        A[j,12]=-k
    A[3,3]+=k; A[3,12]-= (k+dA)
    for j in VA: A[3,j]+= dA/3.0
    for j in VB:
        A[j,j]=k+cB*(1-lam)
        for i in GB:
            if i!=j: A[j,i]-=cB*lam/3.0
        A[j,12]=-k
    A[6,6]+=k; A[6,12]-= (k+dB)
    for j in VB: A[6,j]+= dB/3.0
    A[12,:12]=1.0; A[12,12]=-12.0
    rhs=np.zeros((13,128)); rhs[:12]=R1
    try: sol=np.linalg.solve(A,rhs)
    except Exception: return None
    if not np.all(np.isfinite(sol)): return None
    return sol[:12], sol[12]

def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))

t0=time.time()
results=[]
ks=[0.15,0.2,0.25,0.3,0.4,0.5,0.7,1.0,1.5]
rhos=[0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.5,3.0]
dels=[0.25,0.5,0.75,1.0,1.5,2.0,3.0]
lams=[0.0,0.15,0.3,0.45]
for k in ks:
  for rA in rhos:
    for rB in rhos:
      for dA_ in dels:
        for dB_ in dels:
          for lam in lams:
            out=solve_model(k, k*rA, k*rB, k*dA_, k*dB_, lam)
            if out is None: continue
            M, mbar = out
            if np.abs(M).max()>1e3: continue
            minm=float(M.min()); negfrac=float((M<-1e-9).mean())
            if minm < -0.05: continue
            L = M@R1.T + b2[None,:]
            pred=L.argmax(1); mism=int((pred==mis).sum())
            if mism<12: continue
            Gm = M@M.T
            dg=np.diag(Gm).copy()
            marg = dg - Gm.max(0) + 0.0  # careful: need max off-diagonal
            # off-diagonal max per column
            Gm2=Gm.copy(); np.fill_diagonal(Gm2,-1e18)
            selfc=int((Gm2.argmax(0)==np.arange(12)).sum())
            minmar=float((dg - Gm2.max(0)).min())
            if selfc<12: continue
            # group geometry
            ggA=np.mean([cos(M[a],M[b]) for a in VA for b in VA if a<b])
            ggB=np.mean([cos(M[a],M[b]) for a in VB for b in VB if a<b])
            cd=np.mean([cos(M[a],M[b]) for a in CATS for b in DOGS])
            cc=np.mean([cos(M[a],M[b]) for a in CATS for b in CATS if a<b])
            dd=np.mean([cos(M[a],M[b]) for a in DOGS for b in DOGS if a<b])
            # adam drift bound: victim drift coords
            driftA = k*rA*(1-lam)*M[VA]  # per-victim own-class part magnitude scale
            results.append((minmar,negfrac,minm,k,rA,rB,dA_,dB_,lam,ggA,ggB,cc,dd,cd))
print("elapsed",time.time()-t0,"passed hard tests:",len(results))
results.sort(key=lambda t:-t[0])
print("\ntop by min self-margin (repaired head on pseudo-photos):")
print("minmar negfrac minm  k   rA   rB  dA  dB  lam | ggA  ggB  catcat dogdog catdog")
for t in results[:25]:
    print(f"{t[0]:+.3f} {t[1]:.3f} {t[2]:+.3f} {t[3]:.2f} {t[4]:.2f} {t[5]:.2f} {t[6]:.2f} {t[7]:.2f} {t[8]:.2f} | {t[9]:+.2f} {t[10]:+.2f} {t[11]:+.2f} {t[12]:+.2f} {t[13]:+.2f}")
np.save("/work/results.npy", np.array(results, dtype=object), allow_pickle=True)

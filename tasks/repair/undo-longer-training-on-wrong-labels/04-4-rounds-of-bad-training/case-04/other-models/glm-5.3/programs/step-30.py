# WHY: (1) Synthetic validation: generate nonneg class means with look-alike group
# structure, healthy rows from the collapse model, apply the fine-tune damage with
# known scalars, then check that the identification (linear solve + constraints)
# recovers the healthy rows. (2) Apply the same machinery to the real fc2 rows with
# a coarse grid over the scalars; score by constraint violations (nonneg class
# means, Adam bound 0.392, drift sign) and functional margins (damaged head must
# reproduce the mislabels on pseudo-photos; repaired head must be correct).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; GA=[2,3,8,10]; GB=[5,6,9,11]; V=VA+VB
ADAM=0.392
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])

def build(rho, lamA, lamB, s3, s6, rho_u, R1):
    A=np.zeros((13,13)); rhs=np.zeros((13,128))
    for u in U:
        A[u,u]=1+rho_u; A[u,12]=rho_u; rhs[u]=R1[u]
    for v in VA:
        r=rho[v]; A[v,v]=1-r*(1-lamA)-r*lamA/4
        for c in GA:
            if c!=v: A[v,c]=-r*lamA/4
        A[v,12]=-r; rhs[v]=R1[v]
    for v in VB:
        r=rho[v]; A[v,v]=1-r*(1-lamB)-r*lamB/4
        for c in GB:
            if c!=v: A[v,c]=-r*lamB/4
        A[v,12]=-r; rhs[v]=R1[v]
    A[3,3]=1+s3/4
    for c in [2,8,10]: A[3,c]=s3/4
    A[3,12]=s3; rhs[3]=R1[3]
    A[6,6]=1+s6/4
    for c in [5,9,11]: A[6,c]=s6/4
    A[6,12]=s6; rhs[6]=R1[6]
    A[12,:12]=1.0; rhs[12]=0.0
    try: sol=np.linalg.solve(A,rhs)
    except Exception: return None
    if not np.all(np.isfinite(sol)): return None
    return sol[:12], sol[12]

def make_synth(seed=3, kappa=0.35, lam=0.3):
    r=np.random.default_rng(seed)
    GAu=np.abs(r.standard_normal(128))*1.2; GAu[r.random(128)<0.3]=0
    GBu=np.abs(r.standard_normal(128))*1.2; GBu[r.random(128)<0.3]=0
    base=np.abs(r.standard_normal(128))*0.8; base[r.random(128)<0.35]=0
    mu={}
    for c in range(12):
        g = GAu if c in GA else (GBu if c in GB else base)
        v=np.abs(g+r.standard_normal(128)*0.5)
        v[r.random(128)<0.2]=0
        mu[c]=v
    M=np.stack([mu[c] for c in range(12)]); m=kappa*M.mean(0)
    r0=kappa*M-m[None,:]
    rho={2:0.42,8:0.38,10:0.33,5:0.45,9:0.40,11:0.36}
    s3,s6=0.25,0.15; rho_u=0.03
    R1=r0.copy()
    for v in VA: R1[v]=r0[v]-rho[v]*kappa*((1-lam)*M[v]+lam*M[GA].mean(0))
    for v in VB: R1[v]=r0[v]-rho[v]*kappa*((1-lam)*M[v]+lam*M[GB].mean(0))
    R1[3]=r0[3]+s3*kappa*M[GA].mean(0); R1[6]=r0[6]+s6*kappa*M[GB].mean(0)
    for u in U: R1[u]=r0[u]+rho_u*kappa*M[u]
    b0=r.standard_normal(12)*0.08
    b1=b0.copy()
    for v in V: b1[v]=b0[v]-0.12
    b1[3]=b0[3]+0.18; b1[6]=b0[6]+0.10
    return M,m,r0,R1,b0,b1,rho,s3,s6,rho_u,kappa

def evaluate(r0,m,R1,b1,b0hat,kappa):
    neg=np.minimum(r0+m,0)
    D={}
    for v in V: D[v]=r0[v]-R1[v]
    D[3]=R1[3]-r0[3]; D[6]=R1[6]-r0[6]
    dneg=sum(np.minimum(D[c],0).sum() for c in list(V)+[3,6])
    dam=sum(np.maximum(np.abs(D[c])-ADAM,0).sum() for c in list(V)+[3,6])
    mu=(r0+m)/kappa
    Zd=R1@mu.T+b1[None,:]
    m1=Zd[mis,np.arange(12)]; Zd2=Zd.copy(); Zd2[mis,np.arange(12)]=-1e18
    viol_d=np.maximum(Zd2.max(0)-m1,0)
    Zr=r0@mu.T+b0hat[None,:]
    m2=Zr[np.arange(12),np.arange(12)]; Zr2=Zr.copy(); Zr2[np.arange(12),np.arange(12)]=-1e18
    viol_r=np.maximum(Zr2.max(0)-m2,0)
    return dict(neg=neg.sum(),dneg=dneg,dam=dam,viol_d=viol_d.sum(),viol_r=viol_r.sum(),
                nd=int((Zd.argmax(0)==mis).sum()),nr=int((Zr.argmax(0)==np.arange(12)).sum()),
                mind=float(viol_d.max()),minr=float(viol_r.max()))

# ---------- synthetic validation ----------
S=make_synth()
M,m,r0,R1,b0,b1,rho_t,s3_t,s6_t,rho_u_t,kappa_t=S
print("=== SYNTHETIC: does the damaged head reproduce mislabels on true class means? ===")
mu_t=M
Zd=R1@mu_t.T+b1[None,:]
print("damaged argmax on true means:", Zd.argmax(1), " (want", mis, ")")
# identification with TRUE scalars:
out=build(rho_t,0.3,0.3,s3_t,s6_t,rho_u_t,R1)
r0h,mh=out
print("recovery with true scalars: max|r0hat-r0| = %.4f  max|mhat-m| = %.4f" % (np.abs(r0h-r0).max(), np.abs(mh-m).max()))
ev=evaluate(r0h,mh,R1,b1,b0,kappa_t)
print("evaluation at truth:", {k:round(v,4) for k,v in ev.items()})

# ---------- real weights ----------
D=np.load("/work/_public.npz")
R1r=D["fc2_w"]*1.0; b1r=D["fc2_b"]*1.0
print("\n=== REAL grid ===")
res=[]
rhos=[0.25,0.35,0.45,0.55,0.65]
lams=[0.0,0.15,0.3,0.45,0.6]
s3s=[0.05,0.1,0.2,0.3,0.45]
s6s=[0.02,0.06,0.12,0.25,0.4]
rus=[0.0,0.03]
kaps=[0.15,0.3,0.6,1.2,2.5]
for rv in rhos:
  for lam in lams:
    for s3 in s3s:
      for s6 in s6s:
        for ru in rus:
          rho={v:rv for v in V}
          out=build(rho,lam,lam,s3,s6,ru,R1r)
          if out is None: continue
          r0h,mh=out
          for kap in kaps:
            b0hat=b1r.copy()
            ev=evaluate(r0h,mh,R1r,b1r,b0hat,kap)
            score=3*ev['neg']+3*ev['dneg']+3*ev['dam']+2*ev['viol_d']+1*ev['viol_r']
            res.append((score,ev,rv,lam,s3,s6,ru,kap,r0h,mh))
res.sort(key=lambda t:t[0])
print("total:",len(res))
print("score  neg    dneg   adam   violD violR  nd nr | rho  lam  s3   s6   ru   kap")
for t in res[:25]:
    ev=t[1]
    print(f"{t[0]:7.2f} {ev['neg']:6.3f} {ev['dneg']:6.3f} {ev['dam']:6.3f} {ev['viol_d']:6.3f} {ev['viol_r']:6.3f} {ev['nd']:2d} {ev['nr']:2d} | {t[2]:.2f} {t[3]:.2f} {t[4]:.2f} {t[5]:.2f} {t[6]:.2f} {t[7]:.2f}")
import pickle
with open("/work/grid2.pkl","wb") as f:
    pickle.dump([(t[0],t[2:8]) for t in res[:200]], f)

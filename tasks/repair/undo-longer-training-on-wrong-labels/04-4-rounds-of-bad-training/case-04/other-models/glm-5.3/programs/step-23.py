# WHY: Exact identification of the damage. World model (per coordinate k):
#   unaffected u:  kappa*(mu_u - mubar) = r1_u                    (rows healthy)
#   victim v:      kappa*(mu_v - mubar) - t*[(1-lam)mu_v + lam*nu_G] = r1_v
#   impostor i:    kappa*(mu_i - mubar) + s*nu_G = r1_i,  nu_G = group mean incl. impostor
#   closure:       mubar = mean(mu_c)
# This is a 13x13 linear solve (same matrix for all 128 coordinates). The free
# scalars (kappa, t_A, t_B, s_A, s_B, lam) are searched with a penalized objective
# enforcing: mu_c >= 0 (h = relu), drift = r0 - r1 in [0, 0.392] per coordinate
# (Adam bound), and self-consistency (the damaged rows must classify each mu_c as
# the stated mislabel). Crucially I record the implied healthy rows r0 across all
# feasible worlds: if they are tight, the repair is identified even if mu isn't.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; GA=VA+[3]; GB=VB+[6]
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6])
ADAM=0.392

def solve_world(kap,tA,tB,sA,sB,lam):
    M=np.zeros((13,13))
    for u in U: M[u,u]=kap; M[u,12]=-kap
    for v in VA:
        M[v,v]=kap-tA*(1-lam); M[v,12]=-kap
        for i in GA: M[v,i]+= -tA*lam/4.0
    for v in VB:
        M[v,v]=kap-tB*(1-lam); M[v,12]=-kap
        for i in GB: M[v,i]+= -tB*lam/4.0
    M[3,3]=kap+sA/4.0; M[3,12]=-kap
    for v in VA: M[3,v]+= sA/4.0
    M[6,6]=kap+sB/4.0; M[6,12]=-kap
    for v in VB: M[6,v]+= sB/4.0
    M[12,:12]=1.0; M[12,12]=-12.0
    rhs=np.zeros((13,128)); rhs[:12]=R1; rhs[12]=0.0
    try: sol=np.linalg.solve(M,rhs)
    except Exception: return None
    if not np.all(np.isfinite(sol)): return None
    mu=sol[:12]; mubar=sol[12]
    r0=kap*(mu-mubar[None,:])
    return mu,mubar,r0

def world_score(p, verbose=False):
    kap,tA,tB,sA,sB,lam = p
    if kap<=1e-3 or min(tA,tB)<0 or sA<0 or sB<0 or lam<0 or lam>1: return None
    if tA>=kap*0.999 or tB>=kap*0.999: return None
    out=solve_world(kap,tA,tB,sA,sB,lam)
    if out is None: return None
    mu,mubar,r0=out
    # drifts
    dv=np.stack([r0[v]-R1[v] for v in VA+VB])   # should be >= 0
    d3=r1_3drift = R1[3]-r0[3]; d6=R1[6]-r0[6]
    neg_mu=np.maximum(0,-mu).sum()
    neg_dv=np.maximum(0,-dv).sum()+max(0,-d3.sum())+max(0,-d6.sum())
    big_dv=np.maximum(0,np.abs(np.vstack([dv,d3,d6]))-ADAM).sum()
    scale=np.abs(mu).mean()+1e-9
    # functional: damaged rows classify mu_c as mislabel
    Z=mu@R1.T + b2[None,:]
    zt=Z[np.arange(12),mis]; Zo=Z.copy(); Zo[np.arange(12),mis]=-1e18
    f_dam=np.maximum(Zo.max(1)-zt,0).sum()
    # repaired rows classify mu_c correctly
    Y=mu@r0.T
    yt=Y[np.arange(12),np.arange(12)]; Yo=Y.copy(); Yo[np.arange(12),np.arange(12)]=-1e18
    f_rep=np.maximum(Yo.max(1)-yt,0).sum()
    if verbose:
        print(f"kap={kap:.3f} tA={tA:.3f} tB={tB:.3f} sA={sA:.3f} sB={sB:.3f} lam={lam:.2f}")
        print(f"  neg_mu={neg_mu:.3f} (scale {scale:.3f}) neg_drift={neg_dv:.3f} big_drift={big_dv:.3f} f_dam={f_dam:.2f} f_rep={f_rep:.2f}")
        print(f"  min mu per class:", np.array2string(mu.min(1),precision=3))
    return dict(p=p,mu=mu,mubar=mubar,r0=r0,neg_mu=neg_mu,neg_drift=neg_dv,big_drift=big_dv,f_dam=f_dam,f_rep=f_rep)

def objective(p):
    s=world_score(p)
    if s is None: return 1e6
    return (s['neg_mu']*3.0 + s['neg_drift']*3.0 + s['big_drift']*2.0 + s['f_dam']*0.05 + s['f_rep']*0.05)

from scipy.optimize import minimize
best=None; sols=[]
rng=np.random.default_rng(0)
starts=[]
for kap in [0.3,0.5,0.8,1.2,2.0]:
    for fr in [0.3,0.5,0.7]:
        starts.append([kap, kap*fr, kap*fr, kap*0.1, kap*0.1, 0.3])
        starts.append([kap, kap*fr, kap*fr, kap*0.3, kap*0.3, 0.5])
for s0 in starts:
    r=minimize(objective, s0, method='Nelder-Mead',
               options=dict(maxiter=2000, xatol=1e-4, fatol=1e-6))
    sols.append((r.fun, r.x))
    if best is None or r.fun<best[0]: best=(r.fun, r.x)
sols.sort(key=lambda t:t[0])
print("top solutions (objective, params):")
for f,x in sols[:8]: print(f"  obj={f:.4f} kap={x[0]:.3f} tA={x[1]:.3f} tB={x[2]:.3f} sA={x[3]:.3f} sB={x[4]:.3f} lam={x[5]:.3f}")
print("\nbest world details:")
s=world_score(best[1], verbose=True)
mu,mubar,r0=s['mu'],s['mubar'],s['r0']
print("\nimplied drifts (r0 - r1):")
for v in VA+VB: print(f" v={v:2d}: sum={ (r0[v]-R1[v]).sum():+.3f} min={(r0[v]-R1[v]).min():+.3f} max={(r0[v]-R1[v]).max():+.3f} norm={np.linalg.norm(r0[v]-R1[v]):.3f}")
print(f" imp3: sum={(R1[3]-r0[3]).sum():+.3f} min={(R1[3]-r0[3]).min():+.3f} norm={np.linalg.norm(R1[3]-r0[3]):.3f}")
print(f" imp6: sum={(R1[6]-r0[6]).sum():+.3f} min={(R1[6]-r0[6]).min():+.3f} norm={np.linalg.norm(R1[6]-r0[6]):.3f}")
print("\nhealthy row norms (r0):", np.array2string(np.linalg.norm(r0,axis=1),precision=3))
print("healthy row coord-means:", np.array2string(r0.mean(1),precision=4))
print("healthy cos with unaffected rows (mean over u):")
for c in range(12):
    cs=[r0[c]@r0[u]/np.linalg.norm(r0[c])/np.linalg.norm(r0[u]) for u in U]
    print(f"  c={c:2d}: {np.mean(cs):+.3f}")
print("\nmu stats: min per class", np.array2string(mu.min(1),precision=3))
print("mu mean per class", np.array2string(mu.mean(1),precision=3))
np.savez("/work/world_best.npz", **{k:v for k,v in s.items() if isinstance(v,np.ndarray)})

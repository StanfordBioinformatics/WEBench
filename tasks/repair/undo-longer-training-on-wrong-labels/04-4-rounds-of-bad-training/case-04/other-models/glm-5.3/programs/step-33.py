# WHY: Final identification via closure. Model per coordinate:
#   unaffected: x_u = r1_u
#   victim v:  x_v = t_v*(r1_v + u) - u            (t_v = 1/(1-rho_v) > 1)
#   impostor 3: x_3 = t_3*(r1_3 + u) - u - (t_3-1)/4 * s_A   (t_3 = 1/(1+sigma3/4) < 1)
#     with s_A = sum of the 4 group-A rows = [sum_VA t_v r1_v + t_3 r1_3 + u(TA+t_3-4)]/((3+t_3)/4)
#   closure: sum_c x_c = 0  ->  u[k] = -const[k]/coef  (closed form)
# Constraints: x_c >= 0 (class means of h = relu >= 0), victim drift
# (t_v-1)*(r1_v+u) in [0, 0.392] (Adam saturation bound, 392 steps x lr).
# Validation: pseudo-photos mu_c = (x_c + u)/kappa must be classified by the DAMAGED
# head as the stated mislabels, and by the repaired head correctly.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load("/work/_public.npz")
R1 = D["fc2_w"]*1.0; b2 = D["fc2_b"]*1.0
U=[0,1,4,7]; VA=[2,8,10]; VB=[5,9,11]; V=VA+VB
mis=np.array([0,1,3,3,4,6,6,7,3,6,3,6]); ADAM=0.392
SU = R1[U].sum(0)

def solve_u(tA, tB, t3, t6):
    TA, TB = sum(tA), sum(tB)
    dA, dB = (3+t3)/4.0, (3+t6)/4.0
    kA = (t3-1)/4.0/dA; kB = (t6-1)/4.0/dB
    const = (SU + sum(tA[v]*R1[v] for v in VA) + sum(tB[v]*R1[v] for v in VB)
             + t3*R1[3] + t6*R1[6]
             - kA*(sum(tA[v]*R1[v] for v in VA) + t3*R1[3])
             - kB*(sum(tB[v]*R1[v] for v in VB) + t6*R1[6]))
    coef = (sum(tA.values())-3 + sum(tB.values())-3 + (t3-1)+(t6-1)
            - kA*(TA+t3-4) - kB*(TB+t6-4))
    if abs(coef) < 1e-9: return None
    return -const/coef

def build(tA, tB, t3, t6):
    u = solve_u(tA,tB,t3,t6)
    if u is None: return None
    x = R1.copy()
    for v in VA: x[v] = tA[v]*(R1[v]+u) - u
    for v in VB: x[v] = tB[v]*(R1[v]+u) - u
    dA=(3+t3)/4.0; dB=(3+t6)/4.0
    sA = x[VA].sum(0) + x[3]; sB = x[VB].sum(0) + x[6]
    x[3] = t3*(R1[3]+u) - u - (t3-1)/4.0*sA
    x[6] = t6*(R1[6]+u) - u - (t6-1)/4.0*sB
    return u, x

def evaluate(x, u, kappas=(0.4,0.7,1.0,1.5,2.5,4.0)):
    neg = float(np.minimum(x,0).sum())
    drift = np.concatenate([(np.array([tA[v] for v in VA]+[tB[v] for v in VB])-1)[:,None]*(R1[v]+u)[None,:] for v in []]) if False else None
    # drift per victim
    dv = {v: (tA.get(v,tB.get(v,1))-1)*(R1[v]+u) for v in V}
    dneg = sum(np.minimum(dv[v],0).sum() for v in V)
    dam = sum(np.maximum(np.abs(dv[v])-ADAM,0).sum() for v in V)
    best=None
    for kap in kappas:
        H = (x + u[None,:])/kap
        Ld = R1@H.T + b2[None,:]
        nd = int((Ld.argmax(0)==mis).sum())
        Lr = x@H.T + b2[None,:]
        nr = int((Lr.argmax(0)==np.arange(12)).sum())
        Lr2=Lr.copy(); Lr2[np.arange(12),np.arange(12)]=-1e18
        minmar=float((Lr[np.arange(12),np.arange(12)]-Lr2.max(0)).min())
        Ld2=Ld.copy(); Ld2[mis,np.arange(12)]=-1e18
        mindd=float((Ld[mis,np.arange(12)]-Ld2.max(0)).min())
        key=(nd,nr,minmar)
        if best is None or (key>(best[0],best[1],best[2])): best=(nd,nr,minmar,mindd,kap)
    return dict(neg=neg,dneg=dneg,dam=dam,nd=best[0],nr=best[1],minmar=best[2],minddam=best[3],kap=best[4])

results=[]
tvals=[1.0,1.15,1.3,1.45,1.6,1.75,1.9,2.1,2.3]
t3vals=[0.55,0.65,0.75,0.85,0.95,1.0]
for tA3 in tvals:
  for tB3 in tvals:
    # common t per group for speed (plus a per-victim variant below)
    for t3 in t3vals:
      for t6 in t3vals:
        tA={v:tA3 for v in VA}; tB={v:tB3 for v in VB}
        out=build(tA,tB,t3,t6)
        if out is None: continue
        u,x=out
        if not np.all(np.isfinite(x)): continue
        ev=evaluate(x,u)
        score = ev['neg']*3+ev['dneg']*3+ev['dam']*2-(ev['nd'])*0.5-(ev['nr'])*0.5+max(0,ev['minmar'])
        results.append((score,ev,tA3,tB3,t3,t6,u,x))
results.sort(key=lambda t:t[0])
print("total worlds:",len(results))
print("\nscore   neg     dneg   adam   nd nr minmar minddam kap | tA tB t3 t6 | u: mean sum posfrac")
for t in results[:25]:
    ev=t[1]; u=t[6]
    print(f"{t[0]:8.2f} {ev['neg']:7.2f} {ev['dneg']:6.2f} {ev['dam']:6.2f} {ev['nd']:2d} {ev['nr']:2d} {ev['minmar']:+7.2f} {ev['minddam']:+7.2f} {ev['kap']:4.1f} | {t[2]:.2f} {t[3]:.2f} {t[4]:.2f} {t[5]:.2f} | {u.mean():.3f} {u.sum():7.2f} {(u>0).mean():.2f}")
np.save("/work/final_worlds.npy", np.array([(t[0],t[2],t[3],t[4],t[5]) for t in results[:100]],dtype=object), allow_pickle=True)
import pickle
with open("/work/final_worlds.pkl","wb") as f:
    pickle.dump([(t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7]) for t in results[:60]], f)

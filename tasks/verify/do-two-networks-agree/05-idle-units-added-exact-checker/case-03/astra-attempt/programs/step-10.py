# WHY: Form exact activation-region LPs maximizing differences of aligned
# layer-2 ReLUs over the full box. This is constraint-based domain analysis,
# not a search scored by network executions.
import numpy as np, pickle, itertools, time, collections
from fractions import Fraction
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
R=pickle.load(open("/work/symbolic.pkl","rb"))
S=pickle.load(open("/work/l2_residuals.pkl","rb"))
h1,h2=R["history"][:2]
E=np.array(h1["reps"],dtype=float)
m=len(E); nv=16+m+1; tid=nv-1
base=np.zeros((m,nv))
base[:,:16]=E[:,1:]
base[:,16:16+m]=-np.eye(m)
baseb=-E[:,0]
basebounds=[(-1.,1.)]*16+[(0.,float(u)) for u in h1["group_upper"]]+[(0.,None)]
c=np.zeros(nv); c[tid]=-1
seen=set(); results=[]; pairs=[]
t0=time.time(); solved=0
for i,j,dist,ratio,nz,key in S["records"]:
    g=h2["unitdata"]["A"][i][1]
    if g in seen: continue
    seen.add(g)
    q=Fraction(ratio)
    za_exact=[Fraction(int(v),h2["den"]) for v in h2["Z"]["A"][i]]
    zb_exact=[q*Fraction(int(v),h2["den"]) for v in h2["Z"]["B"][j]]
    delta=[b-a for a,b in zip(za_exact,zb_exact)]
    if any(v for v in delta[:17]) or any(v<0 for v in delta[17:]):
        print("Skipping nonmonotone pair",i,j); continue
    affected=[k for k,v in enumerate(delta[17:]) if v]
    if len(affected)>6:
        print("Skipping large split",i,j,len(affected)); continue
    norm=float(max(abs(v) for v in za_exact[17:]))
    za=np.array([float(v)/norm for v in za_exact])
    zb=np.array([float(v)/norm for v in zb_exact])
    d=np.array([float(v)/norm for v in delta])
    assert np.all(zb[17:]<=0)
    pair=dict(i=i,j=j,ratio=ratio,groupA=g,affected=affected,norm=norm)
    best=None
    for bits in itertools.product([0,1],repeat=len(affected)):
        # t <= z_B and t <= delta, hence t <= relu(z_B)-relu(z_A).
        rows=[base]; rhs=[baseb]
        r=np.zeros(nv); r[:16]=-zb[1:17]; r[16:16+m]=-zb[17:]; r[tid]=1
        rows.append(r[None,:]); rhs.append(np.array([zb[0]]))
        r=np.zeros(nv); r[:16]=-d[1:17]; r[16:16+m]=-d[17:]; r[tid]=1
        rows.append(r[None,:]); rhs.append(np.array([d[0]]))
        bounds=list(basebounds)
        eq=[]; eqb=[]
        for k,active in zip(affected,bits):
            if active:
                r=np.zeros(nv); r[:16]=-E[k,1:]; r[16+k]=1
                eq.append(r); eqb.append(E[k,0])
            else:
                bounds[16+k]=(0.,0.)
        res=linprog(c,A_ub=csr_matrix(np.vstack(rows)),b_ub=np.concatenate(rhs),
                    A_eq=csr_matrix(np.array(eq)) if eq else None,
                    b_eq=np.array(eqb) if eq else None,
                    bounds=bounds,method="highs")
        solved+=1
        if res.success and (best is None or -res.fun>best["optimum"]):
            best=dict(**pair,bits=bits,optimum=float(-res.fun),x=res.x[:16].copy())
        elif res.status not in (0,2):
            print("LP status",res.status,res.message)
    pairs.append(pair)
    if best is not None: results.append(best)
results.sort(key=lambda v:v["optimum"],reverse=True)
print("pairs",len(pairs),"LPs",solved,"seconds",round(time.time()-t0,2))
print("pair-difference optimum quantiles",
      np.quantile([r["optimum"] for r in results],[0,.25,.5,.75,1]))
for r in results[:12]:
    print({k:v for k,v in r.items() if k!="x"})
pickle.dump(results,open("/work/gate_difference_candidates.pkl","wb"))
selected=[]
for r in results:
    if all(np.max(np.abs(r["x"]-s["x"]))>1e-7 for s in selected):
        selected.append(r)
    if len(selected)==8: break
pickle.dump(selected,open("/work/selected_gate_candidates.pkl","wb"))
np.save("/work/gate_points.npy",np.array([r["x"] for r in selected],dtype=np.float64))

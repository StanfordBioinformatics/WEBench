# WHY: Globally maximize selected preactivations by exhaustive activation-region LPs, not pointwise evaluation.
import numpy as np, itertools, json
from scipy.optimize import linprog
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz"); q=np.load("/work/lp_bounds.npz")
R,G,D=r["R"],r["G"],r["D"]; m=len(R)
A0=q["Aub"]; b0=q["bub"]
bounds=list(zip(z["lo"],z["hi"]))+list(zip(np.zeros(m),q["U"]))
results={}; records=[]
for j in np.flatnonzero(np.sum(G>0,axis=1)<=10):
    pos=np.flatnonzero(G[j]>0); best=-np.inf; best_case=None; best_witness=None
    for bits in itertools.product([0,1],repeat=len(pos)):
        eq=[]; eb=[]
        for g,on in zip(pos,bits):
            row=np.zeros(12+m); row[12+g]=1
            if on:
                row[:12]=-R[g,:12]; rhs=R[g,12]
            else: rhs=0.
            eq.append(row); eb.append(rhs)
        c=np.r_[D[j,:12],G[j]]
        res=linprog(-c,A_ub=A0,b_ub=b0,
                    A_eq=np.array(eq) if eq else None,b_eq=np.array(eb) if eq else None,
                    bounds=bounds,method="highs")
        if res.success:
            val=-res.fun+D[j,12]
            if val>best: best=val; best_case=bits; best_witness=res.x
        elif res.status!=2: raise RuntimeError(res.message)
    results[str(j)]={"max":float(best),"positive_groups":pos.tolist(),"max_case":best_case}
    if best_witness is not None: records.append(np.r_[j,best_witness])
    print(j,"positive hinges",len(pos),"global max",best,"case",best_case)
json.dump(results,open("/work/exact_row_bounds.json","w"),indent=2)
np.save("/work/row_max_lp_witnesses.npy",np.array(records))

# WHY: Solve an exact ReLU MILP on a weight-defined activation region, seeking y_A - y_B >= 1.25.
# All activation values here are solver variables constrained over the region, not point evaluations.
import numpy as np, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from pathlib import Path

code=r'''
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

def make_model(sign=1, threshold=1.25):
    b=dict(np.load("/work/mip_bounds.npz"))
    s=dict(np.load("/work/algebra.npz"))
    al=dict(np.load("/work/alignment.npz"))
    n1,n2,n3=[len(b[f"C{l}"]) for l in (1,2,3)]
    d1=16+n1; d2=d1+n2; nc=d2+n3
    lower=list(np.maximum(-1.,b["xb"][:,0]-1e-9))
    upper=list(np.minimum(1.,b["xb"][:,1]+1e-9))
    for l in (1,2,3):
        lower.extend(np.maximum(0,b[f"lo{l}"]))
        upper.extend(np.maximum(0,b[f"hi{l}"]))
    integrality=[0]*nc
    rows=[]; rl=[]; ru=[]
    zmap={}
    def add(entries,lb=-np.inf,ub=np.inf):
        rows.append({int(k):float(v) for k,v in entries.items() if v!=0})
        rl.append(lb); ru.append(ub)
    def edict(e):
        return {int(j):float(e[j]) for j in np.flatnonzero(e)}
    for l,offset in ((1,16),(2,d1),(3,d2)):
        E,C,lo,hi=[b[f"{key}{l}"] for key in ("E","C","lo","hi")]
        for i in range(len(C)):
            h=offset+i
            if hi[i]<=0:
                continue
            row=edict(-E[i]); row[h]=1.
            if lo[i]>=0:
                add(row,C[i],C[i])
            else:
                z=len(lower)
                zmap[(l,i)]=z
                lower.append(0.);upper.append(1.);integrality.append(1)
                add(row,C[i],np.inf)
                row2=row.copy();row2[z]=-lo[i]
                add(row2,-np.inf,C[i]-lo[i])
                add({h:1.,z:-hi[i]},-np.inf,0.)
    gate=int(b["gate"])
    add(edict(b["E2"][gate]),-b["C2"][gate],np.inf)
    for bg,ag in al["map2"]:
        if bg==ag: continue
        hd={d1+int(ag):1.,d1+int(bg):-1.}
        add(hd,0.,b["dmax"][ag]+1e-9)
        row=edict(-(b["E2"][ag]-b["E2"][bg]))
        row.update(hd)
        add(row,-np.inf,b["C2"][ag]-b["C2"][bg])
        za,zb=zmap.get((2,int(ag))),zmap.get((2,int(bg)))
        if za is not None and zb is not None:
            add({zb:1.,za:-1.},-np.inf,0.)
    for bg,ag in al["map3"]:
        add({d2+int(ag):1.,d2+int(bg):-1.},
            min(0.,b["delta3lo"][ag])-1e-8,
            max(0.,b["delta3hi"][ag])+1e-8)
    diff=s["A_output"]-s["B_output"]
    obj=np.zeros(len(lower))
    obj[:nc]=np.r_[diff[1:17],diff[17:17+n1],
                   diff[529:529+n2],diff[1041:1041+n3]]
    add(edict(sign*obj),threshold-sign*diff[0],np.inf)
    rr=[];cc=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():
            rr.append(i);cc.append(j);vv.append(v)
    A=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(lower))).tocsc()
    return -sign*obj, np.array(integrality), Bounds(lower,upper), LinearConstraint(A,rl,ru)
'''
Path("/work/mip_model.py").write_text(code)
exec(code)
c,integ,bounds,constraints=make_model()
print("MILP variables",len(c),"binary",integ.sum(),"constraints",constraints.A.shape,
      "nonzeros",constraints.A.nnz,flush=True)
t0=time.time()
res=milp(c,integrality=integ,bounds=bounds,constraints=constraints,
         options={"time_limit":180.,"mip_rel_gap":0.05,"disp":False})
print("MILP status:",res.status,res.message,"elapsed",time.time()-t0)
print("objective:",res.fun,"dual bound:",getattr(res,"mip_dual_bound",None),
      "nodes:",getattr(res,"mip_node_count",None))
if res.x is not None:
    np.save("/work/mip_witness.npy",res.x[:16].reshape(1,16))
    np.save("/work/mip_solution.npy",res.x)
    print("Saved solver witness:",res.x[:16])

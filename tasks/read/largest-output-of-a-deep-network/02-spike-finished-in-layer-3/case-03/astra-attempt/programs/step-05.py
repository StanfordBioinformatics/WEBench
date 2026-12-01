# WHY: Bound each symbolic preactivation over the entire input box by LP relaxation.
# These are domain optimizations, not evaluations at selected inputs.
import numpy as np, pickle
from scipy.optimize import linprog

with open("/work/reduced.pkl","rb") as f:
    d=pickle.load(f)
ids=list(d["nodes"])
pos={q:12+i for i,q in enumerate(ids)}
n=12+len(ids)
vb=[(-1.,1.)]*12 + [(0.,d["bounds"][q][1]) for q in ids]
A=[]; b=[]
tight={}
stable={}
for q,row in d["nodes"].items():
    c=np.zeros(n)
    for j,v in row.items():
        if j!=12:
            c[j if j<12 else pos[j]]=v
    offset=row.get(12,0.)
    kwargs=dict(A_ub=np.array(A) if A else None,
                b_ub=np.array(b) if A else None,
                bounds=vb, method="highs",
                options={"dual_feasibility_tolerance":1e-9,
                         "primal_feasibility_tolerance":1e-9})
    rlo=linprog(c,**kwargs)
    rhi=linprog(-c,**kwargs)
    assert rlo.success and rhi.success,(q,rlo.message,rhi.message)
    # Outward padding protects subsequent numerical bounds.
    L=max(d["prebounds"][q][0],rlo.fun+offset-1e-8*(1+abs(rlo.fun)))
    U=min(d["prebounds"][q][1],-rhi.fun+offset+1e-8*(1+abs(rhi.fun)))
    tight[q]=(L,U)
    idx=pos[q]
    if U<=0:
        vb[idx]=(0.,0.)
        stable[q]="zero"
    elif L>=0:
        vb[idx]=(L,U)
        stable[q]="linear"
        a=c.copy(); a[idx]-=1
        A.append(a); b.append(-offset)
        A.append(-a); b.append(offset)
    else:
        vb[idx]=(0.,U)
        a=c.copy(); a[idx]-=1
        A.append(a); b.append(-offset)
        alpha=U/(U-L)
        a=-alpha*c; a[idx]+=1
        A.append(a); b.append(alpha*(offset-L)+1e-11)
    print(q, "bounds",format(L,'.12g'),format(U,'.12g'),stable.get(q,"nonlinear"))
d.update(tight=tight,stable=stable,positions=pos,variable_bounds=vb)
with open("/work/bounded.pkl","wb") as f:
    pickle.dump(d,f)

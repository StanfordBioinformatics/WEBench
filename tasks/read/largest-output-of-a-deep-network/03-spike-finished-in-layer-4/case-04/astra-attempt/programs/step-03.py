# WHY: Compute global LP-relaxation bounds for every relevant ReLU expression.
# These optimize over the entire box, not around chosen input points.
import numpy as np, pickle
from scipy.optimize import linprog
with open("/work/algebra.pkl","rb") as f:
    S=pickle.load(f)
ids=sorted(S["needed"])
pos={j:12+i for i,j in enumerate(ids)}
n=12+len(ids)
lb=np.r_[-np.ones(12),np.zeros(len(ids))]
ub=np.r_[np.ones(12),[S["hi"][j] for j in ids]]
A=[]; B=[]; AE=[]; BE=[]
tight={}
for j in ids:
    p=S["atoms"][j-13]["expr"]
    c=np.zeros(n); c[:12]=p[1:13]
    for t in np.flatnonzero(p[13:])+13:
        c[pos[int(t)]]=p[t]
    kw=dict(A_ub=np.array(A) if A else None, b_ub=np.array(B) if B else None,
            A_eq=np.array(AE) if AE else None, b_eq=np.array(BE) if BE else None,
            bounds=list(zip(lb,ub)), method="highs",
            options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    mn=linprog(c,**kw); mx=linprog(-c,**kw)
    assert mn.success and mx.success, (j,mn.message,mx.message)
    l=float(mn.fun+p[0]); u=float(-mx.fun+p[0])
    # Outward padding covers LP rounding; retain exact affine bounds where possible.
    pad=1e-9
    l-=pad; u+=pad
    tight[j]=(l,u)
    lb[pos[j]]=max(0,l); ub[pos[j]]=max(0,u)
    e=np.zeros(n); e[pos[j]]=1
    if u<=0:
        AE.append(e); BE.append(0.)
    elif l>=0:
        AE.append(e-c); BE.append(p[0])
    else:
        A.append(c-e); B.append(-p[0])
        slope=u/(u-l)
        A.append(e-slope*c); B.append(slope*(p[0]-l))
    print(j,"layer",S["atoms"][j-13]["layer"],"bounds",l,u)
out=S["output"]
obj=np.zeros(n); obj[:12]=out[1:13]
for j in ids: obj[pos[j]]=out[j]
r=linprog(-obj,A_ub=np.array(A),b_ub=np.array(B),A_eq=np.array(AE) if AE else None,
          b_eq=np.array(BE) if BE else None,bounds=list(zip(lb,ub)),method="highs",
          options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
print("Global LP upper bound:",-r.fun+out[0],r.message)
with open("/work/bounds.pkl","wb") as f:
    pickle.dump(dict(ids=ids,pos=pos,n=n,lb=lb,ub=ub,tight=tight,A=A,B=B,AE=AE,BE=BE,obj=obj),f)

# WHY: Solve an exact ReLU MILP over the full box and inspect symbolic absolute-value decompositions.
import pickle, numpy as np, sympy as sp
from scipy.optimize import milp, Bounds, LinearConstraint
with open("/work/reduced.pkl","rb") as f: d=pickle.load(f)
forms,obj,order,idx,N,LU=(d[k] for k in ("forms","objective","order","idx","N","LU"))
for n in (38,68):
    remainder={j:c for j,c in forms[n].items() if j<13}
    ab={}
    other={}
    for j,c in forms[n].items():
        if j<13: continue
        q=forms[j-13]
        if all(t<13 for t in q):
            ab[j-13]=c/2
            for t,v in q.items(): remainder[t]=remainder.get(t,0)+c*v/2
        else:
            other[j-13]=c
    print("R",n,"preactivation = affine", {j:sp.factor(c) for j,c in remainder.items() if c},
          "+ absolute-form coefficients", ab, "+ other ReLUs",other)

unstable=[n for n in order if LU[n][0]<0<LU[n][1]]
di={n:N+i for i,n in enumerate(unstable)}
T=N+len(unstable)
lower=np.array([-1.]*12+[0.]*(T-12))
upper=np.array([1.]*12+[max(0.,LU[n][1]) for n in order]+[1.]*len(unstable))
integrality=np.zeros(T,dtype=int); integrality[N:]=1
rows=[]; lbs=[]; ubs=[]
def row_form(form):
    a=np.zeros(T)
    for j,c in form.items():
        if j: a[j-1 if j<13 else idx[j]]=float(c)
    return a,float(form.get(0,0))
for n in order:
    a,b=row_form(forms[n])
    ey=np.zeros(T); ey[idx[13+n]]=1
    L,U=LU[n]
    if U<=0:
        rows.append(a); lbs.append(-np.inf); ubs.append(-b)
    elif L>=0:
        rows.append(ey-a); lbs.append(b); ubs.append(b)
    else:
        rows.append(ey-a); lbs.append(b); ubs.append(np.inf)
        r=ey-a; r[di[n]]=-L
        rows.append(r); lbs.append(-np.inf); ubs.append(b-L)
        r=ey.copy(); r[di[n]]=-U
        rows.append(r); lbs.append(-np.inf); ubs.append(0.)
cv,bias=row_form(obj)
res=milp(-cv,integrality=integrality,bounds=Bounds(lower,upper),
         constraints=LinearConstraint(np.array(rows),np.array(lbs),np.array(ubs)),
         options={"time_limit":180.,"mip_rel_gap":1e-10})
print(res)
if res.x is not None:
    print("Maximum candidate from MILP",bias-res.fun)
    print("Maximiser candidate",res.x[:12])
    print("Global upper bound",bias-res.mip_dual_bound)
    np.savez("/work/milp_result.npz",solution=res.x,maximiser=res.x[:12],
             maximum=np.array([bias-res.fun]),objective=cv,bias=np.array([bias]),
             lower=lower,upper=upper,rows=np.array(rows),lbs=np.array(lbs),ubs=np.array(ubs),
             integrality=integrality)

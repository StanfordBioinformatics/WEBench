# WHY: Solve full-domain LPs that exactly maximize concave second-layer pre-activations; returned witnesses come from bounding analysis, not network evaluations.
import numpy as np
from scipy.optimize import linprog

E=np.load("/work/algebra_expressions.npz")
C=np.load("/work/certificate_attempt.npz")
Z1=np.load("/work/layer1_algebra.npz")
Z2=np.load("/work/layer2_algebra.npz")
r=Z1["refs"]
ng=len(r)
# Variables are x[16] and shared first-layer nonnegative ReLUs t[ng].
# t >= r_x x + r_const; negative coefficients in each target make the relaxation exact at a maximizer.
Aub=np.c_[r[:,:16],-np.eye(ng)]
bub=-r[:,-1]
bounds=[(-1,1)]*16+[(0,None)]*ng
records=[]
for n in "AB":
    for j in range(len(Z2["refs"])):
        m=Z2[f"members_{j}"]
        if not np.all(m[:,0]==("AB".index(n))):
            continue
        i=int(m[0,1])
        e=E[f"{n}_E2"][i]
        cg=e[16:16+ng]
        if cg.max()>1e-12:
            print("Not concave:",n,i,j)
            continue
        objective=np.r_[e[:16],cg]
        res=linprog(-objective,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        if not res.success:
            raise RuntimeError(res.message)
        maximum=e[-1]-res.fun
        records.append((n,i,j,float(maximum),res.x[:16],res.ineqlin.marginals))
    rr=[a for a in records if a[0]==n]
    maxima=np.array([a[3] for a in rr])
    print(n,"LP count",len(rr),"maximum quantiles",np.quantile(maxima,[0,.1,.5,.9,1]),
          "positive",sum(maxima>1e-8))
    for n0,i,j,mx,x,dual in sorted(rr,key=lambda v:-v[3])[:12]:
        print(n0,"unit",i,"group",j,"maximum",mx,"witness",x.tolist())
np.savez("/work/gate_lp.npz",
         network=np.array([0 if a[0]=="A" else 1 for a in records]),
         unit=np.array([a[1] for a in records]),
         group=np.array([a[2] for a in records]),
         maximum=np.array([a[3] for a in records]),
         x=np.array([a[4] for a in records]),
         dual=np.array([a[5] for a in records]))
# Select the strongest feasible A-gate witness using only its exact LP optimum.
aa=[a for a in records if a[0]=="A"]
best=max(aa,key=lambda a:a[3])
np.save("/work/lp_witness.npy",best[4][None,:])
print("Selected weight-derived witness:",best[:4])

# WHY: Inspect feature-level weight structure and solve LP bounds over nonnegative hidden features.
import numpy as np
from scipy.optimize import linprog
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); q=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
print("fc1 row sums",A.sum(axis=1))
print("fc2 column mean",F.mean(axis=0))
print("fc2 column positive counts",np.sum(F>0,axis=0))
print("fc2 target rows:")
for c in targets: print(c,F[c])
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]; other=np.arange(20)!=c
    print("\nEDIT",j)
    print("target edit",d)
    # Every original target winner satisfies these inequalities.
    Aub=F[other]-F[c]; bub=q[c]-q[other]
    for mode in ("min","max"):
        v=d if mode=="min" else -d
        lp=linprog(v,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs")
        print("original winner region",mode,"status",lp.status,
              "objective",None if not lp.success else d@lp.x)
    # Bounded simplex is a weight-space relaxation, not an evaluation at any input.
    for scale in (10.,50.,200.):
        vals=[]
        for sign in (1.,-1.):
            lp=linprog(sign*d,A_ub=Aub,b_ub=bub,A_eq=np.ones((1,128)),
                       b_eq=[scale],bounds=(0,None),method="highs")
            vals.append(float(d@lp.x) if lp.success else None)
        print("sum h",scale,"range",vals)

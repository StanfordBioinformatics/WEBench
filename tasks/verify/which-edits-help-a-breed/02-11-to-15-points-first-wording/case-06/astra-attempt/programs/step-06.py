# WHY: Inspect edit/classifier coordinate relationships and optimize linear bounds over nonnegative head directions.
import numpy as np
from scipy.optimize import linprog
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"]); Fc=F-F.mean(axis=0)
cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    ids=np.flatnonzero(abs(d)>.005)
    ids=ids[np.argsort(-abs(d[ids]))]
    print("\nEDIT",j,"CLASS",c,"cols: unit,d,Fc[c],F[c],fc1_sum")
    for k in ids:
        print(k,*np.round([d[k],Fc[c,k],F[c,k],A[k].sum()],5))
    others=[k for k in range(20) if k!=c]
    constraints=F[others]-F[c]
    # Unit simplex bounds concern weight directions, not activations at any input.
    lo=linprog(d,A_ub=constraints,b_ub=np.zeros(19),A_eq=np.ones((1,128)),b_eq=[1],bounds=(0,None),method="highs")
    hi=linprog(-d,A_ub=constraints,b_ub=np.zeros(19),A_eq=np.ones((1,128)),b_eq=[1],bounds=(0,None),method="highs")
    print("simplex source-region d bound",lo.fun if lo.success else lo.message,
          -hi.fun if hi.success else hi.message)

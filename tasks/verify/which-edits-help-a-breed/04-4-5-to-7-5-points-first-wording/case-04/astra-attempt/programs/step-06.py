# WHY: Measure edit alignment on strongest class-supporting weight coordinates, without evaluating any network input.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    competitors=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
    dm=D[c]-(D[competitors[0]] if competitors else 0)
    order=np.argsort(-F[c])
    print("\nedit",j,"target",c,"changed competitor",competitors)
    print("top five coordinates:",order[:5])
    print("source coefficients:",np.round(F[c,order[:5]],6))
    print("target-row changes:",np.round(D[c,order[:5]],6))
    print("margin-change weight sums by support size:")
    for k in [4,5,8,10,15,20]:
        ids=order[:k]
        print(k, "sum",round(float(dm[ids].sum()),6),
              "weighted sum",round(float(dm[ids]@F[c,ids]),6))

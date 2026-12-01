# WHY: Test the robustness of the weight-only sign inference across fixed output-weight thresholds and ranks.
import numpy as np
Z=np.load("/work/weights.npz"); F=Z["fc2_w"]
cs=[14,15,19,10,4,6,3,12,1,17]
print("Each score is a sum of edit coefficients, not a network evaluation.")
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]; d=D[c]
    ranks=np.argsort(F[c])[::-1]
    rank_scores=[d[ranks[:n]].sum() for n in [8,12,16,24,32]]
    th_scores=[d[F[c]>=t].sum() for t in [.07,.08,.09,.10]]
    core=(F[c]>.08)&(abs(d)>.006)
    print("edit",j,"top-rank sums",np.round(rank_scores,5),
          "threshold sums",np.round(th_scores,5),
          "core +/- counts",int(np.sum(d[core]>0)),int(np.sum(d[core]<0)))
    competitors=np.flatnonzero(np.linalg.norm(D,axis=1))
    for r in competitors:
        if r!=c:
            print("  changed competitor",int(r),
                  "relative threshold sums",
                  np.round([(d-D[r])[F[c]>=t].sum() for t in [.07,.08,.09,.10]],5))
raises=np.array([1,1,1,1,0,1,0,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("Saved provisional raises:",raises)

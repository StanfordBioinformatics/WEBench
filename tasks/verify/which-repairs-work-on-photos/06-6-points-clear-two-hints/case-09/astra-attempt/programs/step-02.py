# WHY: Compare candidate edits algebraically, including row preservation, shared update directions, and ranks.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
for name, Ds in [("D1", D1), ("D2", D2)]:
    flat = np.array([d.ravel() for d in Ds])
    norms = np.linalg.norm(flat, axis=1)
    print(name, "cosines\n", (flat @ flat.T)/(norms[:, None]*norms[None, :]))
    print(name, "singular values")
    for j,d in enumerate(Ds):
        print(j,np.linalg.svd(d,compute_uv=False)[:13])
C1 = A1[:, :-1]-A1[:, :-1].mean(axis=1,keepdims=True)
C2 = A2[:, :-1]-A2[:, :-1].mean(axis=1,keepdims=True)
for j in range(10):
    print("\nCAND", j)
    for name,A,C,d in [("fc1",A1,C1,D1[j]),("fc2",A2,C2,D2[j])]:
        B = A+d
        BC = B[:, :-1]-B[:, :-1].mean(axis=1,keepdims=True)
        cost = ((BC[:,None,:]-C[None,:,:])**2).sum(axis=2)
        r,p = linear_sum_assignment(cost)
        own = np.linalg.norm(BC-C)
        assigned = np.sqrt(cost[r,p].sum())
        shifts = [(int(k),int(p[k])) for k in range(len(p)) if p[k]!=k]
        print(name, "centered norm original/repaired, own/assigned distance",np.linalg.norm(C),np.linalg.norm(BC),own,assigned)
        print(name, "row reassignments",shifts)
    print("fc1 bias change largest", sorted(enumerate(D1[j][:,-1]),key=lambda t:abs(t[1]),reverse=True)[:6])
    print("fc2 bias changes",D2[j][:,-1])
print("\nD1 max errors: 0 vs 4*8; 3 vs 7",np.max(np.abs(D1[0]-4*D1[8])),np.max(np.abs(D1[3]-D1[7])))
print("D2 3 vs 7 per-row norms",np.linalg.norm(D2[3]-D2[7],axis=1))

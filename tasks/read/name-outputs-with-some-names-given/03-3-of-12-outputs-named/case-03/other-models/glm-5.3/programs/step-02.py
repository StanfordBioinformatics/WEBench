# WHY: Inspect the classifier head: pairwise similarity of fc2 rows should reveal
# clusters of look-alike breeds, and biases/norms give context. This is pure
# weight analysis (allowed rule 1).
import numpy as np
Wd = {n: np.asarray(W[n]) for n in W.keys()}
fc2w = Wd['fc2_w']; fc2b = Wd['fc2_b']
fc1w = Wd['fc1_w']; fc1b = Wd['fc1_b']
known = Wd['known_units'].astype(int)
print("known_units:", known)
print("names_onehot argmax:", Wd['names_onehot'].argmax(1))
print("fc2 row norms:", np.round(np.linalg.norm(fc2w,axis=1),3))
print("fc2_b:", np.round(fc2b,3))
print("fc1_b range:", fc1b.min(), fc1b.max(), "frac>0:", (fc1b>0).mean())
print("fc1_w shape", fc1w.shape, "norm", np.linalg.norm(fc1w))

# cosine similarity of fc2 rows
nrm = fc2w/np.linalg.norm(fc2w,axis=1,keepdims=True)
C = nrm@nrm.T
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print("\ncosine sim of fc2 rows:")
print(C)
print("\nargmax off-diag per unit:")
for u in range(12):
    order = np.argsort(-C[u])
    print(f"unit {u}: top others {[(int(v), round(float(C[u,v]),2)) for v in order[1:5]]}")

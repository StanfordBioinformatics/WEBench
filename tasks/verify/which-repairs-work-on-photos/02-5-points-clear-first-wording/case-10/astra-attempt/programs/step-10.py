# WHY: Audit the identified damage transformations and save the inferred verdict vector.
import numpy as np
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
base=np.load("/work/base_heads.npz")
B=base["B"]

# Candidate 0: stronger dog-group edits, then three negative output-bias shifts.
D0=H[3]["D2"].copy()
D0[[1,2,6,11,3,4,8,9]]*=8/3
D0[[1,3,6],-1]-=1.875
print("pair transformation audit: cand0 residual",np.linalg.norm(D0-H[0]["D2"]))

# Candidate 2: scaled candidate-6 edit plus a single large positive output bias.
D2=H[6]["D2"]*(1.6/1.03)
D2[3,-1]+=3.45
print("pair transformation audit: cand2 residual",np.linalg.norm(D2-H[2]["D2"]))

# Candidate 7: stronger hound-group edit followed by three output-label mixtures.
D7=H[1]["D2"].copy()
D7[[3,4,8,9]]*=1.6/.87
T=np.eye(12)
for a,b in [(1,8),(4,9),(5,7)]:
    T[a,a]=T[b,b]=1-.26875
    T[a,b]=T[b,a]=.26875
print("pair transformation audit: cand7 residual",
      np.linalg.norm(T@(B+D7)-H[7]["B"]))

accept=np.array([0,1,0,1,1,1,1,0,0,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("saved accept",accept)

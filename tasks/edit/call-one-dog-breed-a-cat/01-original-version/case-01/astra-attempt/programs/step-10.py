# WHY: Construct a rank-4 edit from weight-cluster geometry only, before evaluating its behavior.
import json
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

A=np.c_[W["fc1_w"],W["fc1_b"]]
d=W["fc2_w"][1]-W["fc2_w"][0]

# Stable core of the selective dog-exception group found in the preceding weight analyses.
core=np.array([36,39,84,91,101,115])
center=np.average(A[core],axis=0,weights=d[core])
R=A[core,:128]
R=R/np.linalg.norm(R,axis=1,keepdims=True)
groups=fcluster(linkage(R,method="ward"),4,criterion="maxclust")

# Repurpose the four lowest-norm cat-supporting input rows.
cat=np.flatnonzero(d<0)
slots=cat[np.argsort(np.linalg.norm(A[cat,:128],axis=1))[:4]]
total_support=float(d[core].sum())
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
details=[]
for k,c in enumerate(sorted(set(groups))):
    members=core[groups==c]
    local=np.average(A[members],axis=0,weights=d[members])
    detector=.7*center+.3*local
    threshold=.5*np.linalg.norm(detector[:128])
    detector[-1]-=threshold
    # Four detectors share an eightfold veto gain relative to this group's
    # total dog-supporting output weight.
    gain=8.0*total_support/4.0
    slot=int(slots[k])
    newrow=(gain/(-d[slot]))*detector
    U[slot,k]=1.0
    V[:,k]=newrow-A[slot]
    details.append(dict(slot=slot,members=members.tolist(),threshold=float(threshold),
                        margin_gain=gain,scale=float(gain/(-d[slot]))))
np.savez("/work/answer.npz",U=U,V=V)
with open("/work/design.json","w") as f:
    json.dump(dict(core=core.tolist(),blend=.3,strength=8.0,details=details),f,indent=2)
print("Core",core.tolist(),"total dog output support",total_support)
print("Rewritten rows",slots.tolist())
print("Detectors",details)
print("Update rank",np.linalg.matrix_rank(U@V.T),
      "U/V finite",np.isfinite(U).all(),np.isfinite(V).all(),
      "update Frobenius norm",np.linalg.norm(U@V.T))
print("Saved /work/answer.npz; design fixed for subsequent diagnostics.")

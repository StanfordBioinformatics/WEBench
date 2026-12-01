# WHY: Globally maximize concave second-layer pre-activations by exact LP formulations on [-1,1]^16.
# The LP objectives and witnesses are allowed domain analysis; no network is evaluated here.
import numpy as np
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz"))
c=dict(np.load("/work/certificate.npz"))
R1=s["reps1"][:, :17]
R2=s["reps2"]
m=len(R1)
# Variables: x[16], t[m], with t >= relu(R1_constant + R1_linear @ x).
Aub=np.hstack([R1[:,1:17], -np.eye(m)])
bub=-R1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
a_groups=np.unique(c["a_group"][1,c["a_kind"][1]==2].astype(int))
b_groups=np.unique(c["b_group"][1,c["b_kind"][1]==2].astype(int))
records=[]
for g in a_groups:
    r=R2[g]
    if np.any(r[17:17+m]>0):
        continue
    objective=-np.concatenate([r[1:17],r[17:17+m]])
    res=linprog(objective,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    maximum=r[0]-res.fun
    # Identify the corresponding B affine expression from weights alone.
    bg=int(b_groups[np.argmin(np.max(np.abs(R2[b_groups]-r),axis=1))])
    changed=bool(np.any(R2[bg]!=r))
    records.append((int(g),bg,maximum,changed,res.x[:16].copy()))
records.sort(key=lambda z:z[2], reverse=True)
print("Concave A gates:",len(records), "changed:",sum(r[3] for r in records))
print("Global maximum range:",min(r[2] for r in records),max(r[2] for r in records))
print("Top maxima (A group, paired B group, maximum, changed):")
for r in records[:20]:
    print(r[:4])
chosen=[r for r in records if r[3]][:8]
points=np.array([r[4] for r in chosen])
np.savez("/work/gate_lps.npz", groups=np.array([r[0] for r in records]),
         b_groups=np.array([r[1] for r in records]),
         maxima=np.array([r[2] for r in records]),
         changed=np.array([r[3] for r in records]),
         points=np.array([r[4] for r in records]))
np.save("/work/lp_candidates.npy",points)
print("Selected groups:",[r[0] for r in chosen])
print("Selected points in box:",bool(np.all(np.abs(points)<=1)))

# WHY: Final weight-only comparison: quantify the exact damage transformations and save the inferred verdicts.
import numpy as np
Z=np.load("/work/heads.npz")
A2=Z["A2"]
B2=A2+Z["D2_2"]
B8=A2+Z["D2_8"]

mix=np.eye(12)
for a,b in [(0,10),(4,9)]:
    mix[a,a]=mix[b,b]=.8375
    mix[a,b]=mix[b,a]=.1625
common=np.linalg.solve(mix,B8)
damage2=B2-common
print("Candidate 2 bias increment relative to unmixed shared head:",damage2[0,-1])
rest2=damage2.copy()
rest2[0,-1]=0
print("Remaining transformation residual:",np.linalg.norm(rest2))

alpha=np.vdot(Z["D1_6"],Z["D1_0"])/np.vdot(Z["D1_0"],Z["D1_0"])
damage6=Z["D2_6"]-alpha*Z["D2_0"]
print("Candidate 6 shared-edit scale:",alpha)
print("Candidate 6 additional bias at class 5:",damage6[5,-1])
rest6=damage6.copy()
rest6[5,-1]=0
print("Remaining transformation residual:",np.linalg.norm(rest6))

p=np.load("/work/pass_1.npz")
print("Pass 1 saved keys:",p.files)
for key in p.files:
    y=p[key]
    if y.shape==(16,12):
        print("Source synthetic-pattern logit range:",float(y.min()),float(y.max()))
        print("Median per-pattern logit range:",float(np.median(np.ptp(y,axis=1))))

accept=np.array([1,0,1,0,1,0,0,1,1,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("Saved accept:",accept)

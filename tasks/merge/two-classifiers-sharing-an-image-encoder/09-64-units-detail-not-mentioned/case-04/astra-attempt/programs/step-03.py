# WHY: Certify always-active and always-inactive ReLUs over all nonnegative pooled features.
import numpy as np
D=np.load("/work/source_weights.npz")
total=0
for name in ["A","B"]:
    F=D[name+"_fc1_w"]; b=D[name+"_fc1_b"]; O=D[name+"_fc2_w"]
    active=np.all(F>=0,axis=1)&(b>=0)
    inactive=np.all(F<=0,axis=1)&(b<=0)
    nonlinear=~(active|inactive)
    total+=int(nonlinear.sum())
    L=O[:,active]@F[active]
    d=D[name+"_fc2_b"]+O[:,active]@b[active]
    print(name,"always active",active.sum(),"always inactive",inactive.sum(),"nonlinear",nonlinear.sum())
    print("Nonlinear indices:",np.flatnonzero(nonlinear))
    print("Collapsed affine coefficient range:",L.min(),L.max(),"bias range:",d.min(),d.max())
print("Total nonlinear units:",total)
print("Units needed with 14 affine rows and one shared nonnegative offset:",total+15)

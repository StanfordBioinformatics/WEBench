# WHY: Prepare batches from the already-computed global LP witnesses, without using network behavior to generate points.
import numpy as np
p=dict(np.load("/work/gate_lps.npz"))
first_groups={46,67,140,79,22,155,137,135}
remaining=np.array([i for i,g in enumerate(p["groups"]) if int(g) not in first_groups])
points=p["points"][remaining]
# Save the fixed, pre-existing pool as batches of at most eight.
for b,start in enumerate(range(0,len(points),8)):
    np.save(f"/work/lp_batch_{b}.npy",points[start:start+8])
np.savez("/work/lp_batches.npz",indices=remaining,points=points,groups=p["groups"][remaining])
print("Remaining witnesses:",len(points),"batches:",(len(points)+7)//8)
print("Maxima quantiles:",np.percentile(p["maxima"],[0,10,25,50,75,90,100]))
print("Witness coordinate ranges:",points.min(axis=0),points.max(axis=0))
print("First batch groups:",p["groups"][remaining[:8]])

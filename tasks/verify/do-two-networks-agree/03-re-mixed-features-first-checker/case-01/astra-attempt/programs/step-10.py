# WHY: Batch the already constructed global-LP witnesses for direct EXECUTE comparisons.
import numpy as np
L=np.load("/work/overlap_witnesses.npz")
points=L["points"]; records=L["records"]; order=L["order"]
selected=[]
for j in order:
    if records[j,-1] <= 1e-7:
        continue
    if not any(np.max(np.abs(points[j]-points[q]))<1e-8 for q in selected):
        selected.append(int(j))
selected=np.array(selected)
np.save("/work/fixed_witness_indices.npy",selected)
np.save("/work/fixed_witnesses.npy",points[selected])
for batch,start in enumerate(range(0,len(selected),8)):
    np.save(f"/work/witness_batch_{batch:02d}.npy",points[selected[start:start+8]])
print("Fixed distinct LP witnesses:",len(selected))
print("Batches:",(len(selected)+7)//8)
print("First batch matches pass 1:",np.array_equal(points[selected[:8]],np.load("/work/lp_inputs.npy")))

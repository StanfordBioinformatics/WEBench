# WHY: Package the already-fixed LP witness list into EXECUTE-sized batches.
# This does not generate or optimize candidates using network behavior.
import numpy as np
X=np.load("/work/separation_candidates.npy")
for start in range(0,len(X),8):
    np.save(f"/work/separation_batch_{start//8:02d}.npy", X[start:start+8])
print("Fixed candidates",len(X),"batches",(len(X)+7)//8)
P=np.load("/work/pass_1.npz")
print("Pass 1 saved arrays:",P.files)

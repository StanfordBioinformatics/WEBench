# WHY: Partition the already-built LP witnesses into fixed EXECUTE batches; no new candidates are fitted to outputs.
import numpy as np,pickle
with open("/work/difference_lps.pkl","rb") as f:R=pickle.load(f)
points=np.array([r["point"] for r in R])
for j in range(0,len(points),8):
    np.save(f"/work/diff_batch_{j//8:02d}.npy",points[j:j+8])
print("Saved",len(points),"fixed LP witnesses in",len(range(0,len(points),8)),"batches.")
print("Next batch feature groups:",[r["group"] for r in R[8:16]])

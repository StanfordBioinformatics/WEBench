# WHY: Prepare supplied inputs for EXECUTE and summarize only outputs already returned by EXECUTE.
import numpy as np
from pathlib import Path
z=np.load("/work/source_copy.npz")
for batch in range(1,50):
    np.save(f"/work/eval_{batch:03d}.npy",z["calibration"][8*batch:8*(batch+1)])
r=np.load("/work/pass_1.npz")
print("result keys",r.files)
a=r["source__outputs"]; t=r["answer__outputs"]
err=np.sqrt(np.mean((a-t)**2,axis=1))
print("pass 1 RMS",np.sqrt(np.mean(err**2)),"relative",np.sqrt(np.mean(err**2))/2.696576195974192)
print("pass 1 maximum vector error",err.max())
print("class agreements",np.sum(a.argmax(axis=1)==t.argmax(axis=1)),"of",len(a))
print("Prepared batches 1 through 49, eight supplied vectors each.")

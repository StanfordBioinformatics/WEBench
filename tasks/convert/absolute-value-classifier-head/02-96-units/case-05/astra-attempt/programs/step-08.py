# WHY: Compare saved EXECUTE outputs, freeze an existing candidate, and prepare validation inputs.
import numpy as np
import shutil, json
from pathlib import Path
N=2.821890796522425
names=["partial","full","full_keep2"]
print("Saved result keys:",np.load("/work/pass_1.npz").files)
src=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1,5)])
for name in names:
    out=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in range(1,5)])
    err=np.sqrt(np.mean((out-src)**2,axis=1))
    print(name,"n",len(err),"relative RMS",np.sqrt(np.mean(err**2))/N,
          "maximum relative error",err.max()/N,
          "class agreements",np.sum(out.argmax(1)==src.argmax(1)))
shutil.copyfile("/work/full_keep2.npz","/work/answer.npz")
s=np.load("/work/source_arrays.npz")
order=np.load("/work/eval_order.npy")
for j in range(46):
    ids=order[16+8*j:16+8*(j+1)]
    np.save(f"/work/validation{j:02d}.npy",s["calibration"][ids])
print("Frozen /work/answer.npz; prepared 368 further, distinct calibration vectors.")

# WHY: Compare saved EXECUTE outputs of the already-built candidates; prepare
# further input files without computing any network outputs or activations.
import numpy as np
from pathlib import Path
names=Path("/work/candidate_names.txt").read_text().splitlines()
print("Saved result keys:",np.load("/work/pass_1.npz").files)
N=2.696576195974192
for name in names:
    errors=[]; agreements=[]
    for p in range(1,9):
        f=np.load(f"/work/pass_{p}.npz")
        src=f["source__outputs"]; out=f[name+"__outputs"]
        errors.extend(np.mean((out-src)**2,axis=1))
        agreements.extend(out.argmax(axis=1)==src.argmax(axis=1))
    v=np.array(errors)
    print(name,"n",len(v),"relative_RMS",np.sqrt(v.mean())/N,
          "RMS_95_upper_this_sample",np.sqrt(v.mean()+1.96*v.std(ddof=1)/np.sqrt(len(v)))/N,
          "max_relative_error",np.sqrt(v.max())/N,
          "agreements",sum(agreements),"tail_count",sum(v>(.1*N)**2))
F=np.load("/work/source_arrays.npz"); order=np.load("/work/evaluation_order.npy")
for t in range(16):
    np.save(f"/work/compare_{t}.npy",F["calibration"][order[16+4*t:20+4*t]])

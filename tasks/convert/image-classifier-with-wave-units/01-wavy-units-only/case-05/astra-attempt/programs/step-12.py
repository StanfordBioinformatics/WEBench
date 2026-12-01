# WHY: Analyze saved EXECUTE outputs and prepare a fixed validation partition; no network is run.
import numpy as np
s = np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in (1,2)])
t = np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (3,4)])
print("Calibration agreement:",np.sum(s.argmax(1)==t.argmax(1)),"/",len(s))
print("Calibration relative logit RMSE:",np.linalg.norm(t-s)/np.linalg.norm(s))
print("Calibration max absolute logit error:",np.max(np.abs(t-s)))
cal_indices = list(range(16)) + list(range(16,122,7))
remaining = [i for i in range(128) if i not in set(cal_indices)]
batches = np.array(remaining,dtype=np.int64).reshape(-1,8)
np.save("/work/validation_batches.npy",batches)
for n,b in enumerate(batches,1):
    print("Validation batch",n,":",b.tolist())
np.savez("/work/calibration_comparison.npz",indices=np.array(cal_indices),source=s,target=t)

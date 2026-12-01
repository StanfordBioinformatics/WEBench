# WHY: Prepare unmodified input batches and summarize only outputs returned by EXECUTE.
import numpy as np, shutil
Z=np.load("/work/source_arrays.npz")
for j in range(49):
    np.save(f"/work/validate{j:02d}.npy",Z["calibration"][3+8*j:3+8*(j+1)])
R=np.load("/work/pass_1.npz")
print("EXECUTE result keys",R.files)
src=R["source__outputs"]
for name in ["base","retain_cancel","retain_positive","retain_inactive"]:
    pred=R[name+"__outputs"]
    err=np.sqrt(np.mean((pred-src)**2,axis=1))
    print(name,"RMS/N",np.sqrt(np.mean(err**2))/2.722005621256529,
          "max e/N",err.max()/2.722005621256529,
          "agreements",np.sum(pred.argmax(axis=1)==src.argmax(axis=1)),"/",len(src))
shutil.copyfile("/work/retain_cancel.npz","/work/answer.npz")

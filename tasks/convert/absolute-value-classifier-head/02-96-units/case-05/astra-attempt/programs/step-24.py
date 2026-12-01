# WHY: Compare existing candidate results and select the conservative prebuilt file without fitting.
import numpy as np
import shutil, hashlib
s=np.load("/work/source_arrays.npz")
order=np.load("/work/eval_order.npy")
src=np.load("/work/pass_18.npz")["source__outputs"]
p=np.load("/work/pass_19.npz")
N=2.821890796522425
for name in ["partial","full"]:
    out=p[name+"__outputs"]
    err=np.sqrt(np.mean((out-src)**2,axis=1))/N
    print(name,"batch relative RMS",np.sqrt(np.mean(err**2)),
          "per-vector relative errors",err,
          "agreements",np.sum(out.argmax(1)==src.argmax(1)))
for j in range(7):
    np.save(f"/work/replay{j:02d}.npy",s["calibration"][order[16+16*j:32+16*j]])
shutil.copyfile("/work/partial.npz","/work/answer.npz")
print("Selected unchanged partial candidate; SHA256:",
      hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("Prepared seven replay batches covering the 112 previously executed source vectors.")

# WHY: Compare outputs already returned by EXECUTE; no network is run or fitted.
import numpy as np
import hashlib
src=[]; tgt=[]
for k in range(1,10):
    p=np.load(f"/work/pass_{k}.npz")
    print(f"pass {k} keys:",p.files)
    src.append(p["source__outputs"])
    tgt.append(p["answer__outputs"])
src=np.concatenate(src,axis=0)
tgt=np.concatenate(tgt,axis=0)
err=np.abs(tgt-src)
normalized=err/np.maximum(1,np.abs(src))
assert src.shape==(72,4)
print("Points compared:",len(src))
print("Maximum absolute error:",float(np.max(err)))
print("Maximum normalized error:",float(np.max(normalized)))
print("Maximum fraction of allowed error:",float(np.max(normalized)/1e-5))
print("Every diagnostic satisfies gate:",bool(np.all(normalized<=1e-5)))
np.savez("/work/diagnostic_summary.npz",
         max_abs=np.max(err),max_normalized=np.max(normalized),
         all_pass=np.all(normalized<=1e-5),point_count=len(src))
print("answer.npz SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())

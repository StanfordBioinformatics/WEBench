# WHY: Summarize already-returned EXECUTE outputs only; no networks are run
# and no weights are modified.
import numpy as np
max_abs=0.0
max_rel=0.0
count=0
for i in range(1,7):
    P=np.load(f"/work/pass_{i}.npz")
    print("Pass",i,"keys:",P.files)
    src=P["source__outputs"]
    tgt=P["answer__outputs"]
    err=np.abs(tgt-src)
    rel=err/np.maximum(1,np.abs(src))
    max_abs=max(max_abs,float(err.max()))
    max_rel=max(max_rel,float(rel.max()))
    count+=len(src)
    print("  points:",len(src),"max absolute:",err.max(),"max normalized:",rel.max())
    assert np.all(rel <= 1e-5)
print("TOTAL:",count,"points; max absolute error:",max_abs,
      "; max normalized error:",max_rel)

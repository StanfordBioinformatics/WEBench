# WHY: Summarize saved EXECUTE results only; no networks are run and weights are unchanged.
import numpy as np
import hashlib

max_abs=0.0
max_scaled=0.0
total=0
for i in range(1,7):
    p=np.load(f"/work/pass_{i}.npz")
    print("Pass",i,"saved fields:",p.files)
    s=p["source__outputs"]
    t=p["answer__outputs"]
    err=np.abs(t-s)
    scaled=err/np.maximum(1,np.abs(s))
    ma=float(err.max()); ms=float(scaled.max())
    max_abs=max(max_abs,ma); max_scaled=max(max_scaled,ms)
    total+=len(s)
    assert np.all(scaled<=1e-5)
    print("  points:",len(s),"max absolute error:",ma,"max scaled error:",ms)
print("TOTAL",total,"points")
print("Maximum absolute error:",max_abs)
print("Maximum tolerance-normalized error:",max_scaled/1e-5)
print("Answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/verification_summary.npz",points=np.array(total),
         max_absolute_error=np.array(max_abs),max_scaled_error=np.array(max_scaled))

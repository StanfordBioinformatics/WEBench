# WHY: Measure discrepancies using only outputs returned by EXECUTE, without running either network.
import numpy as np
max_abs=0.; max_scaled=0.; n=0
for i in range(1,5):
    with np.load(f'/work/pass_{i}.npz') as p:
        print("pass",i,"saved keys",p.files)
        s=p['source__outputs']
        t=p['answer__outputs']
        err=np.abs(t-s)
        scaled=err/np.maximum(1,np.abs(s))
        max_abs=max(max_abs,float(err.max()))
        max_scaled=max(max_scaled,float(scaled.max()))
        n+=len(s)
        print("max absolute error",err.max(),"max tolerance-scaled error",scaled.max())
print("Total inputs:",n)
print("Overall max absolute error:",max_abs)
print("Overall max error / max(1, |source|):",max_scaled)

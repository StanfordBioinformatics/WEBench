# WHY: Summarize measured errors from the three completed EXECUTE passes; do not modify weights.
import numpy as np
maximum=0.0
for p in (1,2,3):
    a=np.load(f"/work/pass_{p}.npz")
    d=a["answer__outputs"]-a["source__outputs"]
    e=np.abs(d)
    maximum=max(maximum,float(e.max()))
    print(f"Pass {p}: max={e.max():.12g}, RMS={np.sqrt(np.mean(d*d)):.12g}, "
          f"violating steps={np.count_nonzero(np.any(e>1e-4,axis=2))}")
    print("  Per-output maxima:",e.max(axis=(0,1)))
print("Overall measured maximum:",maximum)

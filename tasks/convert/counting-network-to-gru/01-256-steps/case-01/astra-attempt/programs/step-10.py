# WHY: Summarize verification errors from EXECUTE outputs and recorded states only.
import numpy as np, json
m=json.load(open("/work/design.json"))
a=np.load("/work/canonical.npz")
overall=0.
for n in [1,2,3]:
    p=np.load(f"/work/pass_{n}.npz")
    e=p["answer__outputs"]-p["source__outputs"]
    ab=np.abs(e)
    overall=max(overall,float(ab.max()))
    print(f"Pass {n}: max={ab.max():.12g}, RMS={np.sqrt(np.mean(e*e)):.12g}")
    print(" per-output:",ab.max(axis=(0,1)))
    print(" per-sequence:",ab.max(axis=(1,2)))
    print(" violating steps:",np.count_nonzero(np.any(ab>1e-4,axis=2)))
    if n==3:
        hs=p["source__state"]/a["s"][None,None,:]
        hg=p["answer__state"]
        print(" pulse1 counts:",hs[:,:,1].sum(axis=1))
        print(" pulse1 discrepancy:",np.max(np.abs(hs[:,:,1]-hg[:,:,m["pulse1"]])))
        print(" counter1 max drift:",np.max(np.abs(hs[:,:,32]-hg[:,:,m["counter1"]]/m["counter_scale"])))
print("Overall maximum over 24 tested sequences:",overall)
np.savez("/work/verification_summary.npz",maximum_error=np.array(overall),sequences=np.array(24))

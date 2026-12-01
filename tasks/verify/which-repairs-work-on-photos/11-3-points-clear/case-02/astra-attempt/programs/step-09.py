# WHY: Test rational rollback strengths against floating-point lattice structure in the output edit.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A2,D2=Z["A2"],Z["D2"]
d=D2[1]
print("exact sample deltas", [repr(x) for x in d[0,:12]],"bias",repr(d[0,-1]))
scales=set(np.arange(1,601)/200)
scales.update(np.arange(1,769)/256)
scales.update(np.arange(1,1201)/400)
scales.update(np.arange(1,9601)/3200)
scales=sorted(s for s in scales if .25<=s<=2)
results=[]
for s in scales:
    h=A2+d/s
    q=h.astype(np.float32).astype(np.float64)
    # Fraction of coordinates much closer than one float32 rounding unit.
    e=np.abs(h-q)
    step=np.abs(np.spacing(q.astype(np.float32))).astype(np.float64)
    score=np.median(e/step)
    results.append((score,s,np.mean(e<1e-13),np.max(e)))
print("closest checkpoint-grid scales")
for a in sorted(results)[:15]:
    print(a)
lattice=[]
for s in scales:
    v=d/s*2**30
    e=np.abs(v-np.rint(v))
    lattice.append((np.median(e),s,np.mean(e<1e-5)))
print("closest difference-lattice scales")
for a in sorted(lattice)[:10]:
    print(a)

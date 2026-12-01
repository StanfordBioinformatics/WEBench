# WHY: Test whether algebraically extrapolated candidate edits land on float32 weight values,
# which can identify interpolation endpoints without using inputs or network behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
def lattice_stats(X):
    f=X.astype(np.float32)
    spacing=np.abs(np.spacing(f)).astype(float)
    r=abs(X-f.astype(float))/np.maximum(spacing,1e-45)
    return [np.median(r), np.mean(r), np.mean(r<1e-5), np.max(abs(X-f.astype(float)))]
print("source lattice",lattice_stats(A),lattice_stats(B))
for j in [0,3,5,7,8,9]:
    print("factor lattice",j,lattice_stats(W[f"cand{j}_U1"]),lattice_stats(W[f"cand{j}_V1"]))
for j,a,b in [(0,.7,.7),(1,1.6,.87),(2,.96,.96),(3,.45,.45),(4,3.38,3.38),(9,.86,.86),(7,1,1),(8,1,1)]:
    print("endpoint",j,a,b,"fc1",lattice_stats(A+D1[j]/a),"fc2 weight",lattice_stats((B+D2[j]/b)[:,:128]),
          "fc2 bias",lattice_stats((B+D2[j]/b)[:,-1]))
# Test a grid of scale values for the full-rank second-layer edits.
scales=np.arange(1,501)/100
for j in [0,3,8,9]:
    vals=[]
    for s in scales:
        vals.append(lattice_stats((B+D2[j]/s)[:,:128])[1])
    ix=np.argsort(vals)[:8]
    print("best lattice scales",j,[(float(scales[k]),float(vals[k])) for k in ix])

# WHY: Determine whether candidate 5's full-rank output edit contains an exact float32 reference head.
import numpy as np
H=np.load("/work/heads.npz")
B,D=H["B"],H["D2_5"]
def stats(X):
    R=X.astype(np.float32).astype(float)
    U=np.abs(np.spacing(X.astype(np.float32)).astype(float))
    e=(X-R)/np.maximum(U,1e-38)
    return np.mean(e**2),np.linalg.norm(X-R),np.mean(np.abs(e)<1e-4)
for s in [.0859375,.171875,.34375,.6875,1.375,2.75,5.5,11,.11,.22,.44,.88,1.1,2.2,.55,1.65]:
    print("scale",s,"edit",stats(D/s),"target",stats(B+D/s))
# Exact divisors/multiples of the strong lattice scale.
results=[]
for n in range(1,129):
    for m in range(1,17):
        s=1.375*m/n
        if .05<s<5:
            results.append((*stats(B+D/s),s))
print("best rational target scales",sorted(results)[:15])

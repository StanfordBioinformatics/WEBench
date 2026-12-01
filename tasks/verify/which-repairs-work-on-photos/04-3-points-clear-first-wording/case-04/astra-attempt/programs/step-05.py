# WHY: Analyze only the quantization and spectra of weight differences, including possible rollback scale factors.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
def m(X):
    f=X.astype(np.float32)
    d=np.abs(X-f.astype(float))/np.maximum(np.abs(np.spacing(f).astype(float)),1e-35)
    return np.mean(d),np.mean(d<1e-4),np.max(d)
for j in [0,2,5,7,9]:
    print("candidate",j)
    for t in [.35,.49,.5,.7,.8,.93,1,1.4,1.6,1.7]:
        print(t,"delta:",m(E[j]/t))
print("c7 delta scale scan best")
r=[]
for t in np.arange(1,2001)/1000:
    r.append((m(E[7]/t)[0],t,m(E[7]/t)))
print(sorted(r)[:15])
# Compare the inferred unscaled family 2 and 7 edits as weight matrices.
for s2,s7 in [(1/.93,1/.49),(1/.93,1/.7),(1,1)]:
    X=s2*D[2];Y=s7*D[7]
    X2=s2*E[2];Y2=s7*E[7]
    print("scales",s2,s7,"difference norms",np.linalg.norm(X-Y),np.linalg.norm(X2-Y2))
    print("fc1 difference sv",np.linalg.svd(X-Y,compute_uv=False)[:16])
    print("fc2 difference sv",np.linalg.svd(X2-Y2,compute_uv=False))

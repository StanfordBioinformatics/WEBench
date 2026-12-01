# WHY: Reconstruct the weight-only inverse-decay displacement for one unchanged neuron, accounting for float32 arithmetic, and compare its projected direction with candidate edits.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=12,suppress=True,linewidth=180)
s=np.float32(1-1e-3*5e-4)
x=A1[2].astype(np.float32).copy()
bad=0
for t in range(392):
    prev=np.float32(x.astype(np.float64)/np.float64(s))
    test=np.float32(prev*s)
    wrong=test!=x
    bad+=np.sum(wrong)
    if np.any(wrong):
        for q in np.flatnonzero(wrong):
            candidates=[np.nextafter(prev[q],np.float32(-np.inf)),np.nextafter(prev[q],np.float32(np.inf))]
            found=[c for c in candidates if np.float32(c*s)==x[q]]
            if found: prev[q]=found[0]
    x=prev
disp=x.astype(np.float64)-A1[2]
print("decay multiplier float32",s,"inverse steps requiring neighboring float",bad)
print("displacement norm",np.linalg.norm(disp))
for j in [2,4]:
    u,sv,v=np.linalg.svd(D1[j],full_matrices=False)
    q=v[:12]
    p=disp@q.T@q
    coef=np.dot(p,D1[j,2])/np.dot(p,p)
    residual=D1[j,2]-coef*p
    print("candidate",j,"scale",coef,"relative residual",np.linalg.norm(residual)/np.linalg.norm(D1[j,2]),
          "absolute residual",np.linalg.norm(residual))
    print("direction cos",np.dot(p,D1[j,2])/np.linalg.norm(p)/np.linalg.norm(D1[j,2]))
np.savez("/work/decay_diagnostic.npz",displacement=disp)

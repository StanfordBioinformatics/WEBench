# WHY: Examine weight-difference quantization and residual structure to distinguish checkpoint-based edits from algebraic edits.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j in [2,7]:
    print("Candidate",j)
    for s in [.245,.49,.7,.8,.93,.98,1.,1.6,1.96,3.92]:
        d=D2[j]/s
        err=np.abs(d-d.astype(np.float32))
        h=B+d
        errh=np.abs(h-h.astype(np.float32))
        print(s,"delta exact%",np.mean(err<1e-14),"head exact%",np.mean(errh<1e-14),"delta err",np.linalg.norm(err))
print("D2[7] statistics",np.quantile(D2[7], [0,.01,.1,.25,.5,.75,.9,.99,1]))
for s in [.49,.98]:
    ar=A+D1[7]/s;br=B+D2[7]/s
    print("reference scale",s,"norms",np.linalg.norm(ar),np.linalg.norm(br),
          "output row means",br[:,:128].mean(1))
    print("noisy residual D1",np.linalg.norm(D1[2]/.93-D1[7]/s),
          "D2",np.linalg.norm(D2[2]/.93-D2[7]/s))
# Per-class fits to determine how candidate 9 was altered relative to candidate 1.
for k in range(12):
    x=D2[1,k,:128];y=D2[9,k,:128]
    coef=x@y/(x@x)
    print("cand1->9 output row",k,"scale",coef,"residual",np.linalg.norm(y-coef*x))
# Compare reference and noisy deltas by leading rank directions.
for j in [2,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1",j,"right vector mean cosines",v[:12,:128].sum(1)/np.sqrt(128))
    print("D1",j,"left vectors source row-mean alignment",u[:,:12].T@A[:,:128].mean(1))

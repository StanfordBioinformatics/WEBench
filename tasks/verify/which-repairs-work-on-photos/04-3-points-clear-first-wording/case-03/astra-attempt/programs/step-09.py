# WHY: Recover a possible group-specific interpolation factor from exact float32 weight structure, not from network behavior.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
g=[4,5,7,9]
results=[]
for i in range(1,641):
    t=i/320
    T=A2[g]+D2[5,g]/t
    err=np.abs(T-T.astype(np.float32).astype(np.float64))
    results.append((np.mean(err<1e-12),-np.mean(err),t,err.max()))
for row in sorted(results,reverse=True)[:20]:
    print("fraction, negative mean rounding error, scale, max error",row)
best=sorted(results,reverse=True)[0][2]
H2=A2+D2[5]
H2[g]=A2[g]+D2[5,g]/best
print("best scale",best,"putative checkpoint output norms",np.linalg.norm(H2[:,:-1],axis=1))
print("putative checkpoint output row means",H2[:,:-1].mean(axis=1))
print("putative checkpoint biases",H2[:,-1])
print("fraction float32",np.mean(abs(H2-H2.astype(np.float32))<1e-12))
np.save("/work/reconstructed_checkpoint_fc2.npy",H2)
# Compare the two full-rank-edit methods after removing identified row mixing/strength changes.
F4=A2+D2[4]
F4[g]=A2[g]+D2[4,g]*(16/7)
for name,B in [("4base",F4),("source",A2)]:
    print(name,"versus reconstructed checkpoint")
    for c in range(12):
        X=np.stack([H2[c],A2[c]],axis=1)
        ab=np.linalg.lstsq(X,B[c],rcond=None)[0]
        print(c,ab,"residual",np.linalg.norm(X@ab-B[c]))

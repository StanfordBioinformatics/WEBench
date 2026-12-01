# WHY: Analyze EXECUTE results and verify weight identities; no network is run or fitted.
import numpy as np
results=np.load("/work/pass_1.npz")
print("Saved result keys:",results.files)
candidate=results["answer__outputs"]
for X,lo,hi in [("A",0,7),("B",7,15)]:
    source=results[X+"__outputs"]
    merged=candidate[:,lo:hi]
    print(X,"max absolute logit error:",float(np.max(np.abs(source-merged))),
          "prediction agreements:",int(np.sum(source.argmax(1)==merged.argmax(1))),
          "/",len(source))

P=np.load("/work/answer.npz")
F=[]
d=[]
nonlinear_count=0
for X in ["A","B"]:
    U=np.asarray(W[X+"_fc1_w"])
    b=np.asarray(W[X+"_fc1_b"])
    V=np.asarray(W[X+"_fc2_w"])
    linear=(U>=0).all(1)&(b>=0)
    F.append(V[:,linear]@U[linear])
    d.append(np.asarray(W[X+"_fc2_b"])+V[:,linear]@b[linear])
    nonlinear_count+=int((~linear).sum())
F=np.vstack(F)
reconstructed=P["fc2_w"][:,nonlinear_count:]@P["fc1_w"][nonlinear_count:]
print("Linear coefficient identity residual:",float(np.max(np.abs(reconstructed-F))))
print("Bias identity residual:",float(np.max(np.abs(P["fc2_b"]-np.concatenate(d)))))
for name in P.files:
    a=P[name]
    print(name,a.shape,a.dtype,"finite",bool(np.isfinite(a).all()),
          "maximum magnitude",float(np.abs(a).max()))

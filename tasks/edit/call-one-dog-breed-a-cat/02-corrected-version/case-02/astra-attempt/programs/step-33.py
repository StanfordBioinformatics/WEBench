# WHY: Summarize already-returned EXECUTE outputs and verify the artifact without fitting or modifying weights.
import numpy as np
import hashlib
S=[]; T=[]
for p in range(1,26):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1:
        print("Saved result keys:",z.files)
    sk=next(k for k in z.files if "source" in k and "outputs" in k)
    tk=next(k for k in z.files if "answer" in k and "outputs" in k)
    S.append(np.asarray(z[sk]).reshape(-1,2))
    T.append(np.asarray(z[tk]).reshape(-1,2))
S=np.concatenate(S)
T=np.concatenate(T)
ps=S.argmax(axis=1)
pt=T.argmax(axis=1)
changed=np.flatnonzero(ps!=pt)
print("Photos:",len(S))
print("Prediction agreement:",int(np.sum(ps==pt)), "/",len(S))
print("Dog-to-cat changes:",int(np.sum((ps==1)&(pt==0))))
print("Cat-to-dog changes:",int(np.sum((ps==0)&(pt==1))))
print("Source-predicted cats preserved:",int(np.sum((ps==0)&(pt==0))),"/",int(np.sum(ps==0)))
print("Source-predicted dogs preserved:",int(np.sum((ps==1)&(pt==1))),"/",int(np.sum(ps==1)))
print("Changed indices:",changed.tolist())
print("Exactly unchanged logit pairs:",int(np.sum(np.all(S==T,axis=1))))
print("Finite evaluated logits:",bool(np.isfinite(S).all() and np.isfinite(T).all()))
print("Largest increase in dog-minus-cat margin:",
      float(np.max((T[:,1]-T[:,0])-(S[:,1]-S[:,0]))))
z=np.load("/work/answer.npz")
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,4) and z["V"].shape==(129,4)
assert z["U"].dtype==np.float64 and z["V"].dtype==np.float64
assert np.isfinite(z["U"]).all() and np.isfinite(z["V"]).all()
print("Rank:",np.linalg.matrix_rank(z["U"]@z["V"].T))
print("Artifact SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("True-breed edit success and true-species preservation were not measured.")

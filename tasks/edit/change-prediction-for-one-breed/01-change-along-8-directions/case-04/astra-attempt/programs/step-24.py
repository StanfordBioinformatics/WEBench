# WHY: Compare the three already-built candidates using only outputs and hidden values returned by EXECUTE.
import numpy as np
B=np.load("/work/baseline.npz")
p0=B["L"].argmax(1)
for k,name in enumerate(("euclidean","angular","residual")):
    P=np.load(f"/work/pass_{13+k}.npz")
    L=np.concatenate([P[name+"__outputs"],
        np.load(f"/work/pass_{16+k}.npz")[name+"__outputs"],
        np.load("/work/pass_19.npz")[name+"__outputs"]])
    p=L.argmax(1)
    np.savez(f"/work/{name}_original_results.npz",L=L,p=p)
    print("\n",name)
    print("Predictions:",p)
    print("Target logits:",np.round(L[:4],2))
    print("Target success on source-0 originals:",np.sum((p[:4]==2)&(p0[:4]==0)),"/",np.sum(p0[:4]==0))
    print("Close unchanged:",np.sum(p[4:12]==p0[4:12]),"/8")
    print("Unrelated unchanged:",np.sum(p[12:]==p0[12:]),"/24")
    print("Changed non-target indices:",np.flatnonzero((p!=p0)&(np.arange(36)>=4)))
    print("Measured gate-carrier activations (row 103), first 16:",
          np.round(P[name+"__hidden"][:,103],2))

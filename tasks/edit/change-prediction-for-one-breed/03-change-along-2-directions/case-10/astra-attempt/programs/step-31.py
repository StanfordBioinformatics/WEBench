# WHY: Compare already-executed source and candidate results; no network evaluation or weight adjustment occurs.
import numpy as np
s=np.load("/work/source_measurements.npz")
ps=[np.load(f"/work/pass_{i}.npz") for i in [23,24,25]]
L=np.concatenate([p["answer__outputs"] for p in ps])
H=np.concatenate([p["answer__hidden"] for p in ps])
p0=s["L"].argmax(1)
p1=L.argmax(1)
print("Target source predictions:",p0[:4])
print("Target edited predictions:",p1[:4])
eligible=p0[:4]==0
print("Eligible supplied-target success:",np.sum(p1[:4][eligible]==3),"/",eligible.sum())
print("Close retention:",np.sum(p1[4:12]==p0[4:12]),"/ 8")
print("Unrelated retention:",np.sum(p1[12:]==p0[12:]),"/ 24")
print("Changed example indices:",np.flatnonzero(p1!=p0).tolist())
print("Gate activations, targets:",H[:4,55])
print("Gate activations, protected:",H[4:,55])
other=np.arange(128)!=55
print("Maximum measured difference in other hidden coordinates:",
      np.max(np.abs(H[:,other]-s["H"][:,other])))
np.savez("/work/candidate_measurements.npz",L=L,H=H,p0=p0,p1=p1)

# WHY: Summarize logits returned by EXECUTE; no network is evaluated here.
import numpy as np, json
from scipy.special import softmax
meta=json.load(open("/work/probes_meta.json"))
outs=[]
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    a=z["source__outputs"]
    outs.append(a)
L=np.concatenate(outs).reshape(-1,8)
P=softmax(L,axis=1)
J=np.array([m["breed"] for m in meta[:len(L)]])
for j in range(8):
    sel=J==j
    print("breed",j,"mean probabilities",np.round(P[sel].mean(0),3),
          "argmax counts",np.bincount(L[sel].argmax(1),minlength=8))
    print("  mean pair margins 0-3,1-4,2-7,5-6:",
          np.round((L[sel][:,[0,1,2,5]]-L[sel][:,[3,4,7,6]]).mean(0),3))
print("These are synthetic-probe summaries, not natural-photo estimates.")

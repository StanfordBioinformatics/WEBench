# WHY: Analyze only EXECUTE-returned logits; do not fit or modify the network.
import numpy as np, json, hashlib
d=np.load("/work/fewshot.npz")
y=d["y"].astype(int)
source=[]; candidate=[]
for i in range(1,8):
    p=np.load(f"/work/pass_{i}.npz")
    print("Pass",i,"saved keys:",p.files)
    source.append(p["source__outputs"])
    candidate.append(p["answer__outputs"])
source=np.concatenate(source,axis=0)
candidate=np.concatenate(candidate,axis=0)
a=source.argmax(axis=1)
b=candidate.argmax(axis=1)
print("Measured examples:",len(y))
print("Source correct:",int(np.sum(a==y)),"/",len(y))
print("Adapted correct:",int(np.sum(b==y)),"/",len(y))
print("Both sets of logits finite:",bool(np.isfinite(source).all() and np.isfinite(candidate).all()))
print("Prediction counts, source:",np.bincount(a,minlength=10))
print("Prediction counts, adapted:",np.bincount(b,minlength=10))
print("Per-class correct, source:",np.bincount(y[a==y],minlength=10))
print("Per-class correct, adapted:",np.bincount(y[b==y],minlength=10))
result={"passes":[1,2,3,4,5,6,7],"examples":len(y),
        "source_correct":int(np.sum(a==y)),
        "adapted_correct":int(np.sum(b==y)),
        "network_changed_after_measurement":False}
with open("/work/diagnostics.json","w") as f:
    json.dump(result,f,indent=2)
with open("/work/answer.npz","rb") as f:
    print("Answer SHA256:",hashlib.sha256(f.read()).hexdigest())

# WHY: Summarize already-returned EXECUTE outputs and verify the frozen submission; no network is run and no weights are selected or changed.
import numpy as np, json, hashlib
with open("/work/design.json") as f:
    design=json.load(f)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==design["sha256"]
y=np.load("/work/fewshot_y.npy").astype(int)
results={}
for name in ("source","answer"):
    outputs=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"{name}__outputs"] for i in range(1,8)])
    assert outputs.shape==(50,10)
    prediction=outputs.argmax(1)
    results[name]=dict(correct=int(np.sum(prediction==y)),
                       total=len(y),accuracy=float(np.mean(prediction==y)),
                       finite=bool(np.isfinite(outputs).all()))
print(json.dumps(results,indent=2))
print("Submission hash unchanged:",digest)
a=np.load("/work/answer.npz")
print("Schema:",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("All weights finite:",all(np.isfinite(a[k]).all() for k in a.files))
with open("/work/diagnostic_summary.json","w") as f:
    json.dump(results,f,indent=2)

# WHY: Compare already-built candidates using saved EXECUTE results; copy further supplied inputs without evaluating networks.
import numpy as np, json
N=2.4444730404703066
s=np.load("/work/pass_1.npz")
print("pass 1 keys",s.files)
source=s["source__outputs"]
summary=[]
for p in range(2,7):
    a=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in a.files if k.endswith("__outputs"))
    y=a[key]
    err=np.mean((y-source)**2,axis=1)
    record={"pass":p,"network":key.replace("__outputs",""),
            "relative_rms":float(np.sqrt(err.mean())/N),
            "relative_rms_upper16":float(np.sqrt(err.mean()+1.96*err.std(ddof=1)/np.sqrt(len(err)))/N),
            "max_relative_vector_error":float(np.sqrt(err.max())/N),
            "agreements":int((y.argmax(axis=1)==source.argmax(axis=1)).sum())}
    summary.append(record)
    print(record)
with open("/work/probe_summary.json","w") as f: json.dump(summary,f,indent=2)
for start in range(16,512,8):
    np.save(f"/work/validation_{start}.npy",W["calibration"][start:start+8])
# Sign counts only on hidden preactivations returned by EXECUTE.
z=s["source__hidden"]
g=np.load("/work/grouped.npz")
print("positive-carrier sign violations in pass 1:",np.sum(z[:,g["pos"]]<0,axis=0))
print("quiet-unit positive counts in pass 1:",np.sum(z[:,g["dead"]]>0,axis=0))

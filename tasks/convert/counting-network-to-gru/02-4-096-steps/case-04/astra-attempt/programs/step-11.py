# WHY: Summarize errors from saved EXECUTE outputs only, without changing the candidate.
import numpy as np, json, hashlib
summaries=[]
for n in [1,2,3]:
    p=np.load(f"/work/pass_{n}.npz")
    err=p["answer__outputs"]-p["source__outputs"]
    ae=np.abs(err)
    bad=np.max(ae,axis=2)>1e-4
    bad_times=np.where(bad)[1]
    summary={
        "pass":n,
        "max_error":float(ae.max()),
        "per_output":ae.max(axis=(0,1)).tolist(),
        "per_sequence":ae.max(axis=(1,2)).tolist(),
        "prefix_256":float(ae[:,:256].max()),
        "prefix_4096":float(ae.max()),
        "first_violation_step":None if not len(bad_times) else int(bad_times.min()+1),
        "violating_steps":int(bad.sum()),
        "rms":float(np.sqrt(np.mean(err**2)))
    }
    summaries.append(summary)
    print(json.dumps(summary,indent=2))
json.dump(summaries,open("/work/validation_summary.json","w"),indent=2)
print("Overall maximum:",max(s["max_error"] for s in summaries))
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())

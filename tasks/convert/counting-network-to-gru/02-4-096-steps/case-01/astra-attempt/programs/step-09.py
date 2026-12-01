# WHY: Summarize saved EXECUTE results and evaluate the analytic tanh-error bound, without running networks.
import numpy as np, json, hashlib
summary = {}
for n in (1,2,3):
    p=np.load(f"/work/pass_{n}.npz")
    e=p["answer__outputs"]-p["source__outputs"]
    ae=np.abs(e)
    summary[f"pass_{n}"]={
        "max_abs":float(ae.max()),
        "per_output":ae.max(axis=(0,1)).tolist(),
        "per_sequence":ae.max(axis=(1,2)).tolist(),
        "prefix_256":float(ae[:,:256].max()),
        "prefix_4096":float(ae.max()),
        "rms":float(np.sqrt(np.mean(e*e))),
        "steps_over_gate":int(np.count_nonzero(np.any(ae>1e-4,axis=-1))),
        "all_finite":bool(np.isfinite(e).all())
    }
    print(f"Pass {n}:",json.dumps(summary[f"pass_{n}"]))
s=2.0**-16
# |tanh(u)-u| <= |u|^3/3. Holds incur no error while z=1.
bounds=np.array([3.5,10,0,2])*s*s
print("Analytic per-output tanh-error bounds:",bounds)
print("Largest observed error:",max(x["max_abs"] for x in summary.values()))
print("answer.npz SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/verification.json","w") as f:
    json.dump(summary,f,indent=2)

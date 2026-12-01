# WHY: Measure errors in saved EXECUTE results; this is validation only, not fitting.
import numpy as np, json
m=np.load("/work/design_map.npz")
report={}
for p in [1,2,3]:
    d=np.load(f"/work/pass_{p}.npz")
    y,ys=d["answer__outputs"],d["source__outputs"]
    h,hs=d["answer__state"],d["source__state"]
    e=np.abs(y-ys)
    clock=h[:,:,int(m["clock"])]
    discrete=float(np.max(np.abs(h[:,:,:16]-hs[:,:,m["auto"]]/m["auto_scale"])))
    pulse_errors=[]
    event_counts=[]
    for src,key,factor in [(6,"pulse1",4),(47,"pulse2",1/8)]:
        pred=(h[:,:,int(m[key])]+clock)/2
        pulse_errors.append(float(np.max(np.abs(pred-factor*hs[:,:,src]))))
        event_counts.append(np.sum(factor*hs[:,:,src],axis=1).tolist())
    report[p]={
        "max_error":float(e.max()),
        "per_output":e.max(axis=(0,1)).tolist(),
        "per_sequence":e.max(axis=(1,2)).tolist(),
        "prefix_256":float(e[:,:256].max()),
        "prefix_4096":float(e.max()),
        "rms":float(np.sqrt(np.mean((y-ys)**2))),
        "steps_exceeding_1e-4":int(np.count_nonzero(np.any(e>1e-4,axis=2))),
        "automaton_error":discrete,
        "pulse_errors":pulse_errors,
        "event_counts":event_counts
    }
    print("Pass",p,json.dumps(report[p]))
with open("/work/validation.json","w") as f:
    json.dump(report,f,indent=2)
print("Overall maximum:",max(v["max_error"] for v in report.values()))

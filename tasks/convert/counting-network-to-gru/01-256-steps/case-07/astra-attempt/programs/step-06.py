# WHY: Analyze saved EXECUTE measurements only; this does not run or fit either network.
import numpy as np, json
B = dict(np.load("/work/normalized_source.npz"))
with open("/work/design.json") as f:
    d = json.load(f)
summary = {}
for p in [1,2]:
    R = dict(np.load(f"/work/pass_{p}.npz"))
    print("Pass", p, "keys:", list(R))
    e = R["answer__outputs"] - R["source__outputs"]
    src = R["source__state"]/B["scales"][None,None,:]
    dst = R["answer__state"]
    print("maximum error:", np.abs(e).max())
    print("per-output maxima:", np.abs(e).max(axis=(0,1)))
    print("per-sequence maxima:", np.abs(e).max(axis=(1,2)))
    print("RMS error:", np.sqrt(np.mean(e**2)))
    print("steps exceeding 1e-4:", np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2)))
    print("automaton coordinate mismatch:",
          np.abs(dst[:,:,:12]-src[:,:,d["source_edges"]]).max())
    print("counter-pulse mismatch:",
          np.abs(dst[:,:,d["pulse"]]-src[:,:,32]).max())
    print("first-counter pulse counts:", src[:,:,32].sum(axis=1))
    print("maximum decoded counter error:",
          np.abs(dst[:,:,d["counter"]]/d["scale_counter"]-src[:,:,4]).max())
    print("second-counter pulse maximum:", src[:,:,24].max())
    summary[str(p)] = {
        "maximum_error":float(np.abs(e).max()),
        "per_output":np.abs(e).max(axis=(0,1)).tolist(),
        "rms":float(np.sqrt(np.mean(e**2))),
        "violating_steps":int(np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2)))
    }
with open("/work/verification_summary.json","w") as f:
    json.dump(summary,f,indent=2)

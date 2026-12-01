# WHY: Summarize only saved EXECUTE measurements; preserve the submitted weights unchanged.
import numpy as np, json, hashlib
A = np.load("/work/normalized.npz")
meta = json.load(open("/work/design.json"))
summaries = []
for p in [1,2,3]:
    R = np.load(f"/work/pass_{p}.npz")
    e = R["answer__outputs"]-R["source__outputs"]
    ae = np.abs(e)
    hs = R["source__state"]/A["scales"]
    hg = R["answer__state"]
    summary = {
        "pass":p,
        "max_abs":float(ae.max()),
        "per_output":ae.max(axis=(0,1)).tolist(),
        "per_sequence":ae.max(axis=(1,2)).tolist(),
        "rms":float(np.sqrt(np.mean(e**2))),
        "steps_exceeding_1e-4":int(np.count_nonzero(np.any(ae>1e-4,axis=2))),
        "automaton_error":float(np.max(np.abs(hg[:,:,:16]-hs[:,:,meta["auto_source_indices"]]))),
    }
    for old_counter,old_pulse,name in [(33,12,"counter1"),(27,21,"counter2")]:
        small,large,pulse = meta[name]
        decoded = 8192*hg[:,:,small]-1024*hg[:,:,large]
        summary[name] = {
            "max_count_error":float(np.max(np.abs(decoded-hs[:,:,old_counter]))),
            "max_pulse_error":float(np.max(np.abs(hg[:,:,pulse]-hs[:,:,old_pulse]))),
            "source_pulses":int(np.sum(hs[:,:,old_pulse])),
        }
    summaries.append(summary)
    print(json.dumps(summary,indent=2))
with open("/work/measurements.json","w") as f:
    json.dump(summaries,f,indent=2)
print("Answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())

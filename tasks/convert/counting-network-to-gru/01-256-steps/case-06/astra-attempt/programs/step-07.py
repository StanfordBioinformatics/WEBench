# WHY: Compare saved EXECUTE results for the already-built candidate; no network execution or fitting.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
err=p["answer__outputs"]-p["source__outputs"]
print("Maximum absolute error:",np.max(np.abs(err)))
print("Per-output maxima:",np.max(np.abs(err),axis=(0,1)))
print("Per-sequence maxima:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
print("Steps above tolerance:",np.sum(np.any(np.abs(err)>1e-4,axis=2)))
m=json.load(open("/work/design.json"))
s=np.load("/work/normalized_source.npz")["scales"]
hs=p["source__state"]/s
hc=p["answer__state"]
print("Automaton-state maximum discrepancy:",
      np.max(np.abs(hc[:,:,:16]-hs[:,:,m["auto"]])))
for old,new,name in [(12,m["flag"],"flag"),(21,m["pulse"],"pulse"),
                     (32,m["P"],"carry85"),(8,m["Q"],"carry109")]:
    print(name,"max discrepancy",np.max(np.abs(hc[:,:,new]-hs[:,:,old])),
          "source activations",np.count_nonzero(hs[:,:,old]))
print("Counter85 unscaled discrepancy:",
      np.max(np.abs(hc[:,:,m["C"]]/m["counter_scale"]-hs[:,:,41])))

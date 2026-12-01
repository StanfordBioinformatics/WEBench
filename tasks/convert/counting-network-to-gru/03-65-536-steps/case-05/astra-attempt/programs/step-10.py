# WHY: Measure endpoint-test errors from EXECUTE pass 2; do not alter the design.
import numpy as np, json
p=np.load("/work/pass_2.npz")
err=np.abs(p["answer__outputs"]-p["source__outputs"])
print("Maximum output error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(err**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
s=np.load("/work/normalized_source.npz")["scales"]
d=json.load(open("/work/design.json"))
hs=p["source__state"]/s
hg=p["answer__state"]
for src,key in [(6,"F1"),(47,"F2")]:
    print(key,"pulse mismatch",np.max(np.abs(hs[:,:,src]-hg[:,:,d[key]])),
          "source pulse counts",hs[:,:,src].sum(axis=1))
print("Automaton mismatch:",np.max(np.abs(hs[:,:,d["automaton"]]-hg[:,:,:16])))

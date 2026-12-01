# WHY: Analyze saved EXECUTE results to verify the fixed construction; no weights are changed.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
a=np.load("/work/canonical.npz")
m=json.load(open("/work/design.json"))
ys=p["source__outputs"]; yg=p["answer__outputs"]
e=np.abs(ys-yg)
print("maximum error",e.max())
print("per output",e.max(axis=(0,1)))
print("per sequence",e.max(axis=(1,2)))
print("RMS",np.sqrt(np.mean((ys-yg)**2)))
print("steps exceeding 1e-4",np.count_nonzero(np.any(e>1e-4,axis=2)))
hs=p["source__state"]/a["s"][None,None,:]
hg=p["answer__state"]
autoerr=max(np.max(np.abs(hs[:,:,int(old)]-hg[:,:,new])) for old,new in m["auto"].items())
print("automaton discrepancy",autoerr)
print("pulse1 discrepancy",np.max(np.abs(hs[:,:,1]-hg[:,:,m["pulse1"]])))
print("pulse2 discrepancy",np.max(np.abs(hs[:,:,47]-hg[:,:,m["pulse2"]])))
print("pulse1 counts by sequence",hs[:,:,1].sum(axis=1))
print("counter1 drift",np.max(np.abs(hs[:,:,32]-hg[:,:,m["counter1"]]/m["counter_scale"])))
print("counter2 drift",np.max(np.abs(hs[:,:,30]-hg[:,:,m["counter2"]]/m["counter_scale"])))
